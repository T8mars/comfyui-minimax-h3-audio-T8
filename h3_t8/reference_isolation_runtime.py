"""Model-scoped installation and runtime evidence. No global patch or persistence."""
from contextvars import ContextVar
from dataclasses import dataclass, field
import logging
import math
import threading

import torch
from comfy import model_prefetch
from comfy.patcher_extension import WrappersMP, get_all_wrappers

from . import reference_isolation as engine

KEY = "t8.h3_reference_isolation"
SCHEMA = KEY + ".v1"
DIFF = "diffusion_model"
BLOCKS = DIFF + "._run_blocks"
MODES = ("off", "isolate", "isolate_host_kv")
_ENV = ContextVar(KEY, default=None)
_VISUAL_CLOCK = ContextVar(KEY+".clock", default=None)
LOG = logging.getLogger(__name__)


@dataclass
class Runtime:
    mode: str
    cap_bytes: int
    # Only immutable numbers/strings are ever saved here, never the session tensors.
    last: dict = field(default_factory=dict)
    lock: object = field(default_factory=threading.Lock)


def _plain_result(mode, status, **more):
    return {"schema": SCHEMA, "requested_mode": mode, "status": status,
            "native_default_changed": False, "portable_cache": False, **more}


def _clocked_block_override(network, original):
    if getattr(original, "__func__", None) is not engine.core.MiniMaxH3Model._run_blocks:
        return "existing_run_blocks_callable"
    for block in getattr(network, "blocks", ()):
        if getattr(block.forward, "__func__", None) is not engine.core.DiTBlock.forward:
            return "existing_block_forward"
        if getattr(block.attn.forward, "__func__", None) is not engine.core.Attention.forward:
            return "existing_attention_forward"
        if any(getattr(m, key, None) for m in (block, block.attn) for key in ("_forward_hooks", "_forward_pre_hooks")):
            return "existing_block_attention_hooks"
    return None


def _options_conflict(options, ours):
    patches = options.get("patches_replace") or {}
    if patches.get("dit") or options.get("optimized_attention_override") is not None:
        return "existing_attention_or_dit_replacement"
    wrappers = get_all_wrappers(WrappersMP.DIFFUSION_MODEL, options)
    if any(w is not ours for w in wrappers):
        return "existing_diffusion_wrapper"
    module = torch.nn.modules.module
    if module._global_forward_hooks or module._global_forward_pre_hooks:
        return "global_module_forward_hooks"
    return None


def _tensor_tag(p):
    try:
        version = p._version
    except RuntimeError:
        # Torch inference tensors lack a version counter. Source-level mutation
        # hooks below are not qualified for this cache.
        version = None
    return (id(p), version, str(p.dtype), tuple(p.shape), str(p.device))


def _weight_tags(network):
    mods = [network.blocks, network.rope]
    embedder = getattr(network, "time_embedder", None)
    if embedder is not None:
        mods.append(embedder)
    tensors = [p for mod in mods for p in (*mod.parameters(), *mod.buffers())]
    table = getattr(network, "adaln_t_table", None)
    if table is not None:
        tensors.append(table)
    return tuple(_tensor_tag(p) for p in tensors)


def _cache_owner(patcher, network):
    if (getattr(patcher, "weight_wrapper_patches", None) or getattr(patcher, "hook_patches", None)
        or getattr(patcher, "current_hooks", None) or getattr(patcher, "injections", None)):
        return "dynamic_weight_or_injection_hook"
    if any(m._forward_hooks or m._forward_pre_hooks for block in network.blocks for m in block.modules()):
        return "reference_submodule_hooks"
    return None


def _delegate(model, mode, reason):
    LOG.warning("H3 reference isolation left the existing MODEL unmodified: %s", reason)
    return model, _plain_result(mode, "delegated", reason=reason)


def configure(model, mode="off", host_cache_gib=8.0):
    if mode not in MODES:
        raise ValueError("Not an H3 reference-isolation mode")
    if mode == "off":
        return model, _plain_result(mode, "disabled_identity")
    cap = float(host_cache_gib)
    if not math.isfinite(cap) or cap < 0:
        raise ValueError("Host reference KV budget must be a finite nonnegative GiB value")
    names = ("get_model_object", "clone", "get_attachment", "set_attachments",
             "add_object_patch", "add_wrapper_with_key")
    if not all(callable(getattr(model, n, None)) for n in names):
        return _delegate(model, mode, "model_has_no_observable_block_patch_api")
    if model.get_attachment(KEY) is not None:
        return _delegate(model, mode, "existing_isolation_node_retained")
    try:
        network, original = model.get_model_object(DIFF), model.get_model_object(BLOCKS)
    except (AttributeError, KeyError):
        return _delegate(model, mode, "no_packed_h3_block_runner")
    if not all(hasattr(network, x) for x in ("blocks", "rope", "_time_embedding", "rope_freqs")):
        return _delegate(model, mode, "no_packed_h3_reference_operations")
    reason = (_clocked_block_override(network, original)
              or _options_conflict(model.model_options.get("transformer_options", {}), None))
    if model.model_options.get("model_function_wrapper") is not None:
        reason = "existing_model_function_wrapper"
    if reason is not None:
        return _delegate(model, mode, reason)

    runtime = Runtime(mode, int(cap*engine.GIB))
    selected = model.clone()

    def outer(executor, *args, **kwargs):
        session = engine.Session(runtime.mode, runtime.cap_bytes)
        guider = executor.class_obj
        token = _ENV.set((runtime, session, guider))
        complete = False
        try:
            result = executor(*args, **kwargs)
            complete = True
            return result
        finally:
            session.clear()
            _ENV.reset(token)
            status = "failed" if not complete else "completed" if session.events else "not_consumed"
            with runtime.lock:
                runtime.last = _plain_result(mode, status, evaluations=list(session.events),
                    isolation_applied=sum(e["status"] == "isolated" for e in session.events),
                    kv_hits=sum(e.get("cache_reused", False) for e in session.events),
                    peak_host_kv_bytes=session.peak_bytes, cached_host_kv_bytes_after_request=0)

    def diffusion(executor, *args, **kwargs):
        scope = _ENV.get()
        if not scope or scope[0] is not runtime:
            return executor(*args, **kwargs)
        options = args[3] if len(args) >= 4 else kwargs.get("transformer_options", {})
        payload = kwargs.get("minimax_payload", args[4] if len(args) > 4 else None)
        reason = _options_conflict(options, diffusion)
        # This setting describes the selected conditioning, not the current target sigma.
        clock = (payload or {}).get("visual_cond_noise_aug", engine.core.VISUAL_COND_TIMESTEP)
        token = _VISUAL_CLOCK.set((runtime, clock, reason))
        try:
            return executor(*args, **kwargs)
        finally:
            _VISUAL_CLOCK.reset(token)

    def blocks(h, t_emb, mod, layout, options):
        scope = _ENV.get()
        if not scope or scope[0] is not runtime:
            return original(h, t_emb, mod, layout, options)
        _, session, guider = scope
        diff_ctx = _VISUAL_CLOCK.get()
        patcher = getattr(guider, "model_patcher", selected)
        why = diff_ctx[2] if diff_ctx and diff_ctx[0] is runtime else "missing_native_diffusion_context"
        why = why or _options_conflict(options, diffusion) or _clocked_block_override(network, original)
        if getattr(patcher, "model_options", {}).get("model_function_wrapper") is not None:
            why = why or "existing_model_function_wrapper"
        if network.training or torch.is_grad_enabled() or model_management_in_training():
            why = why or "training_keeps_native"
        if getattr(model_prefetch, "malloc_graph_enabled", lambda device: False)(h.device):
            why = why or "active_allocation_graph_keeps_native"
        if why:
            session.clear()
            if not any(e["reason"] == why for e in session.events):
                LOG.warning("H3 reference isolation delegated to existing blocks: %s", why)
            session.events.append({"status": "delegated", "reason": why})
            return original(h, t_emb, mod, layout, options)
        cfg = getattr(guider, "cfg", None)
        cache_reason = None
        static_key = None
        if mode == "isolate_host_kv":
            cache_reason = _cache_owner(patcher, network)
            if cfg is None or patcher is None or not hasattr(patcher, "patches_uuid"):
                cache_reason = cache_reason or "no_observable_cfg_or_weight_patch_identity"
            if cache_reason is None:
                static_key = (id(patcher), patcher.patches_uuid, float(cfg), _weight_tags(network))
        return engine.execute(network, h, t_emb, mod, layout, options, session, original,
                              clock=diff_ctx[1], static_key=static_key, cache_disabled_reason=cache_reason)

    selected.set_attachments(KEY, runtime)
    selected.add_object_patch(BLOCKS, blocks)
    selected.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, KEY, outer)
    selected.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, KEY, diffusion)
    return selected, _plain_result(mode, "prepared_not_sampled", host_cache_budget_bytes=runtime.cap_bytes)


def model_management_in_training():
    return getattr(engine.model_management, "in_training", False)


def audit(model):
    getter = getattr(model, "get_attachment", None)
    runtime = getter(KEY) if callable(getter) else None
    if not isinstance(runtime, Runtime):
        return _plain_result(None, "not_installed")
    with runtime.lock:
        return dict(runtime.last) if runtime.last else _plain_result(runtime.mode, "not_sampled")
