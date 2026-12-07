"""Creative, original-H3 LoRA routing for independently loaded Flash MODELs."""
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import re
from weakref import WeakKeyDictionary

import comfy.lora
import comfy.lora_convert
import comfy.utils
from comfy.patcher_extension import PatcherInjection
from comfy.weight_adapter.lora import LoRAAdapter
import torch
from torch.nn import functional as F

from .h3_lora_compat_advanced import (
    LINEAR_LORA_FORMATS, build_minimax_h3_lora_key_map, convert_fastvideo_h3_adapter,
    interpret_file_alpha, load_minimax_h3_lora_model,
)
from .hyperflow_flash_layout import attached_layout, explicit_layout, live_blocks


LOG = logging.getLogger(__name__)
SCHEMA = "t8.h3.flash_creative_lora.v1"
INJECTION = "t8_flash_creative_lora"
_NATIVE = re.compile(r"^diffusion_model\.blocks\.(\d+)\.")
_SOURCE = re.compile(r"^(?:(?:diffusion_model\.)?blocks\.(\d+)\.|lora_unet_blocks_(\d+)_|transformer_blocks\.(\d+)\.)")
_CALL_LEASES = WeakKeyDictionary()
_ABSENT = object()


def _source_index(key):
    match = _SOURCE.match(key)
    return int(next(part for part in match.groups() if part is not None)) if match else None


def _matrix_shape(weight):
    if weight is None:
        return None
    dims = tuple(getattr(weight, "tensor_shape", None) or getattr(weight, "shape", ()))
    return dims if len(dims) == 2 else None


def projection(module):
    """Return layout and (out, in) at the actual callable's boundary."""
    qkv = [getattr(module, f"{slot}_proj", None) for slot in "qkv"]
    if all(qkv):
        parts = [projection(part)[1] for part in qkv]
        if all(parts) and len({dims[1] for dims in parts}) == 1:
            return "split_qkv", (sum(dims[0] for dims in parts), parts[0][1])
    down = _matrix_shape(getattr(getattr(module, "down", None), "weight", None))
    up = _matrix_shape(getattr(getattr(module, "up", None), "weight", None))
    if down and up and down[0] == up[1]:
        return "factored_linear", (up[0], down[1])
    return "dense_or_quantized", _matrix_shape(getattr(module, "weight", None))


def _keys_for_source(model, source_indices):
    native, _ = build_minimax_h3_lora_key_map(model)
    modules = dict(model.named_modules())
    result = {}
    # Do not retain the compact live aliases on a known pruned model: they
    # could silently match a LoRA row trained for an entirely different block.
    for alias, target in native.items():
        path = target if isinstance(target, str) else target[0]
        if not _NATIVE.match(path) and _source_index(alias) is None:
            result[alias] = target
    for path, module in modules.items():
        match = _NATIVE.match(path)
        if not match or path.endswith((".down", ".up")) or projection(module)[1] is None:
            continue
        source = f"blocks.{source_indices[int(match[1])]}.{path[match.end():]}"
        for alias in ("diffusion_model." + source, source, "lora_unet_" + source.replace(".", "_")):
            old = result.setdefault(alias, path + ".weight")
            if old != path + ".weight":
                raise ValueError(f"Ambiguous Flash LoRA alias: {alias}")
    return result, modules


def _normalized_state(raw):
    # PEFT default is a namespace, not a distinct scale. Use the existing
    # exact H3 QKV fusion/half-swap implementation only on its proven layout.
    state = {}
    for key, value in raw.items():
        target = key
        if key.startswith(("transformer_blocks.", "token_refiner.refiner_blocks.")) and key.endswith(
                (".lora_A.default.weight", ".lora_B.default.weight")):
            target = key.replace(".default.weight", ".weight")
        if target in state:
            raise ValueError(f"More than one LoRA tensor addresses {target}")
        state[target] = value
    return state


@dataclass(frozen=True)
class _LayerUpdate:
    path: str
    a: torch.Tensor
    b: torch.Tensor
    scale: float

    def hook(self, calls):
        cached = {}

        def add_delta(module, args, kwargs, output):
            x = args[0] if args else kwargs.get("input", kwargs.get("x"))
            if not isinstance(x, torch.Tensor) or not isinstance(output, torch.Tensor):
                raise TypeError(f"Flash LoRA projection {self.path} did not return a tensor")
            from comfy.quant_ops import QuantizedTensor
            if isinstance(x, QuantizedTensor):
                x = x.dequantize()
            key = x.device, x.dtype
            if key not in cached:
                cached[key] = (self.a.to(*key), self.b.to(*key))
            a, b = cached[key]
            result = output + (F.linear(F.linear(x, a), b) * self.scale).to(output.dtype)
            calls[self.path] = calls.get(self.path, 0) + 1
            return result

        return add_delta


def _make_injection(updates, source_name):
    """Use removable Module hooks; do not replace or restore another node's forward."""
    active = {}

    def release(module, handle):
        handle.remove()
        count, previous = _CALL_LEASES[module]
        if count > 1:
            _CALL_LEASES[module] = (count - 1, previous)
        else:
            del _CALL_LEASES[module]
            if previous is not _ABSENT:
                module.comfy_force_forward = previous
            else:
                module.__dict__.pop("comfy_force_forward", None)

    def install(patcher):
        if id(patcher) in active:
            return
        handles, calls = [], {}
        try:
            for update in updates:
                module = patcher.model.get_submodule(update.path)
                handle = module.register_forward_hook(update.hook(calls), with_kwargs=True)
                # Core SwiGLU fusion may otherwise call FC2 without going
                # through the Module hook. This is limited to patched layers.
                count, previous = _CALL_LEASES.get(module, (0, module.__dict__.get("comfy_force_forward", _ABSENT)))
                _CALL_LEASES[module] = (count + 1, previous)
                handles.append((module, handle))
                module.comfy_force_forward = True
        except BaseException:
            for module, handle in reversed(handles):
                release(module, handle)
            raise
        active[id(patcher)] = handles, calls

    def remove(patcher):
        handles, calls = active.pop(id(patcher), ((), {}))
        for module, handle in reversed(handles):
            release(module, handle)
        if calls:
            LOG.info("T8 Flash creative LoRA forward: %s | %d/%d targets executed | %d projection calls",
                     source_name, len(calls), len(updates), sum(calls.values()))

    return PatcherInjection(inject=install, eject=remove)


def _text(report):
    return json.dumps(report, ensure_ascii=False, allow_nan=False)


def apply_state(model, raw, strength, layout, *, source_name, metadata=None, file_alpha_policy="legacy_tensor_only",
                effective_mode="original_blocks"):
    """Map and register ordinary creative LoRA, not a Flash acceleration checkpoint."""
    source_indices = layout.source_indices if layout else tuple(range(len(live_blocks(model))))
    key_map, modules = _keys_for_source(model.model, source_indices)
    state = _normalized_state(raw)
    extra_shapes = {path + ".weight": dims for path, module in modules.items()
                    if (kind_dims := projection(module))[0] in {"split_qkv", "factored_linear"}
                    and (dims := kind_dims[1]) is not None}
    state, alpha_report = interpret_file_alpha(state, metadata or {}, file_alpha_policy, model.model, key_map,
                                               extra_linear_shapes=extra_shapes)
    state, conversion = convert_fastvideo_h3_adapter(state)
    state = comfy.lora_convert.convert_lora(state)
    parsed = comfy.lora.load_lora(state, key_map, log_missing=False)
    aliases = {}
    for alias, target in key_map.items():
        aliases.setdefault(target, []).append(alias)
    updates, regular, landing, skipped = [], {}, [], []
    consumed = set()
    for target, adapter in parsed.items():
        if not isinstance(target, str) or not target.endswith(".weight") or not isinstance(adapter, LoRAAdapter):
            regular[target] = adapter
            continue
        path = target[:-7]
        module = modules.get(path)
        layout_kind, dims = projection(module)
        b, a, alpha, mid, dora, reshape = adapter.weights
        if dims is None or a.ndim != 2 or b.ndim != 2 or any(x is not None for x in (mid, dora, reshape)):
            # This native parser payload may still be valid for an existing
            # dense weight. A factored callable has no such weight to patch.
            regular[target] = adapter
            continue
        if a.shape[0] < 1 or a.shape[0] != b.shape[1] or (b.shape[0], a.shape[1]) != dims:
            raise ValueError(f"Flash LoRA dimensions at {path}: A={tuple(a.shape)}, B={tuple(b.shape)}, projection={dims}")
        scale = strength * (float(alpha) / a.shape[0] if alpha is not None else 1.0)
        if not math.isfinite(scale):
            raise ValueError(f"Flash LoRA alpha produces nonfinite scale at {path}")
        # Core can share its parser-wide loaded_keys set between adapters.
        # Attribute only the exact A/B objects selected for this destination.
        consumes = set()
        for alias in aliases.get(target, ()):
            for down, up in LINEAR_LORA_FORMATS:
                if state.get(alias + down) is a and state.get(alias + up) is b:
                    consumes.update((alias + down, alias + up))
                    if alias + ".alpha" in state:
                        consumes.add(alias + ".alpha")
                    break
        consumes = sorted(consumes)
        consumed.update(consumes)
        match = _NATIVE.match(path)
        live = int(match[1]) if match else None
        landing.append({"target": path, "source_block": source_indices[live] if live is not None else None,
                        "live_block": live, "representation": layout_kind, "effective_scale": scale, "rank": a.shape[0],
                        "registered": scale != 0, "consumed_keys": consumes})
        if scale:
            updates.append(_LayerUpdate(path, a, b, scale))

    patched = model
    applied_regular = []
    if updates or regular:
        patched = model.clone()
        if regular:
            applied = set(patched.add_patches(regular, strength))
            applied_regular = sorted(map(str, applied))
            for key in regular:
                if key not in applied:
                    skipped.append(str(key))
                else:
                    # Account for the ordinary parser separately; it may
                    # report aggregate rather than per-patch consumption.
                    for alias in aliases.get(key, ()):
                        for suffix in (".alpha", ".diff", ".w_norm", ".set_weight"):
                            if alias + suffix in state:
                                consumed.add(alias + suffix)
        if updates:
            prior = patched.get_injections(INJECTION) or []
            patched.set_injections(INJECTION, [*prior, _make_injection(updates, source_name)])
    dropped = set(layout.dropped) if layout else set()
    dropped_keys = sorted(k for k in state if _source_index(k) in dropped)
    unused = sorted(set(state) - consumed - set(dropped_keys))
    applied_keys = len(updates) + len(applied_regular)
    return patched, {
        "schema": SCHEMA, "status": "registered" if applied_keys else "no_effective_registered_patch",
        "mode": effective_mode, "file": source_name, "strength": strength, "layout": layout.report() if layout else None,
        "bypass_targets": landing, "regular_core_patches_registered": applied_regular,
        "regular_targets_not_registered": skipped, "pruned_tensors": dropped_keys, "unaccounted_tensors": unused,
        "input_tensor_count": len(raw), "conversion": conversion, "file_alpha": alpha_report,
        "injection_order": len(patched.get_injections(INJECTION) or []) if updates else None,
        "scope": "injection registration, not proof of forward execution or visual quality",
    }


def load_creative_lora(model, path, strength=1., *, block_mode="auto", removed="", file_alpha_policy="legacy_tensor_only"):
    strength = float(strength)
    if not math.isfinite(strength):
        raise ValueError("Creative LoRA strength must be finite.")
    if not strength or block_mode == "disabled":
        return model, _text({"schema": SCHEMA, "status": "bypassed", "mode": block_mode, "strength": strength,
                             "file_read": False, "model_preserved": True})
    if block_mode not in {"auto", "original_blocks", "as_loaded"}:
        raise ValueError("Choose auto, original_blocks, as_loaded or disabled.")
    layout = None if block_mode == "as_loaded" else (
        explicit_layout(model, removed) if removed.strip() else attached_layout(model))
    diffusion = getattr(model.model, "diffusion_model", None)
    flagged = torch.is_tensor(getattr(diffusion, "hyperflow_sigmas", None)) or (
        bool(live_blocks(model)) and getattr(diffusion, "endpoint_time_embedder", None) is not None)
    if block_mode == "as_loaded":
        layout = None
    elif layout is None and (flagged or block_mode == "original_blocks"):
        warning = "No proven source block map; no creative LoRA was applied. Supply removed blocks or explicitly choose as_loaded."
        LOG.warning(warning)
        return model, _text({"schema": SCHEMA, "status": "unmapped_preserved", "mode": block_mode,
                             "strength": strength, "model_preserved": True, "warning": warning})
    elif layout is None:
        patched, report = load_minimax_h3_lora_model(model, path, strength, file_alpha_policy=file_alpha_policy)
        return patched, _text({"schema": SCHEMA, "status": "delegated_normal_h3", "mode": block_mode,
                               "warning": "No Flash evidence; the selected MODEL was delegated to the ordinary H3 loader.",
                               "ordinary_loader_report": json.loads(report)})
    raw, meta = comfy.utils.load_torch_file(str(path), safe_load=True, return_metadata=True)
    patched, report = apply_state(model, raw, strength, layout, source_name=Path(path).name, metadata=meta,
                                  file_alpha_policy=file_alpha_policy,
                                  effective_mode="original_blocks" if layout else "as_loaded")
    return patched, _text(report)
