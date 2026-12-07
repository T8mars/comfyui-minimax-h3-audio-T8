"""AnyFlow 2.0 H3 evaluation clocks and curvature-head math.

Independent implementation of the evaluation contract in NVlabs/AnyFlow,
AnyFlow2.0, upstream revision 8da70db572f8b336c219a4a626e017103b372455
(Apache-2.0). These helpers do not register a new ComfyUI node.
"""

from dataclasses import dataclass
import math
from pathlib import Path
import re

import torch
from torch.nn import functional as F


RELEASE_SHIFTS = (12., 3.)
RELEASE_STEPS = 4
FINAL_RAW_SCALE = .6
AUTHOR_HEADS = ("proj_out.basis_proj", "audio_proj_out.basis_proj")
NATIVE_HEADS = ("final_layer.video_out", "final_layer.audio_out")
PEFT_PREFIX = "base_model.model."
BASIS_COUNT = 128
_BODY_SUFFIXES = (".lora_A.weight", ".lora_B.weight")
_QKV = (".attn.q_proj", ".attn.k_proj", ".attn.v_proj")


def evaluation_clocks():
    """Exact raw/shifted evaluation grids; video SIGMAS, never shift twice."""
    # Both release inference YAMLs and the WanGP folded heads use .6. The
    # upstream T2VA demo.py uses .5, which is *not* the folded-head comparison.
    raw = torch.cat((1 - torch.arange(RELEASE_STEPS, dtype=torch.float64)
                     / (RELEASE_STEPS - 1 + FINAL_RAW_SCALE), torch.zeros(1, dtype=torch.float64))).float()
    shifted = tuple(s * raw / (1 + (s - 1) * raw) for s in RELEASE_SHIFTS)
    # Author scheduler supplies model times first; its Euler update subtracts
    # those values. Retain both domains instead of reconstructing r from a UI.
    return raw, shifted, tuple(1 - track for track in shifted)


def release_step(sigma, sample_sigmas):
    expected = evaluation_clocks()[1][0]
    schedule = torch.as_tensor(sample_sigmas).detach().float().cpu().flatten() if sample_sigmas is not None else None
    if schedule is None or schedule.shape != expected.shape or not torch.allclose(schedule, expected, rtol=0, atol=2e-6):
        raise ValueError("AnyFlow 2.0 release heads need the original four-interval video sigma grid")
    actual = float(sigma)
    if not math.isfinite(actual):
        raise ValueError("AnyFlow 2.0 step sigma must be finite")
    near = torch.where((expected[:-1] - actual).abs() <= 2e-6)[0]
    if len(near) != 1:
        raise ValueError("No uniquely trained AnyFlow 2.0 output head for this sigma")
    return int(near[0])


def curvature_weights(t0, t1, shift, n=128):
    """Average triangular RAW-time bases over the shifted H3 model interval."""
    if type(n) is not int or n < 1 or not math.isfinite(shift) or shift <= 0:
        raise ValueError("AnyFlow 2.0 requires a positive basis count and flow shift")
    a, b = torch.broadcast_tensors(torch.as_tensor(t0, dtype=torch.float64), torch.as_tensor(t1, dtype=torch.float64))
    if not bool((torch.isfinite(a) & torch.isfinite(b) & (0 <= a) & (a <= b) & (b <= 1)).all()):
        raise ValueError("AnyFlow 2.0 model times must increase in [0,1]")
    if n == 1:
        return torch.ones_like(a, dtype=torch.float32)[..., None]
    k = shift - 1
    # Model time m=(1-r)/(1+k*r); u=1-r is the abscissa of the tents.
    u0, u1 = shift * a / (1 + k * a), shift * b / (1 + k * b)
    knots = torch.linspace(0, 1, n, dtype=a.dtype, device=a.device)
    width = 1 / (n - 1)

    def integral(lo, hi, flank, slope):
        left, right = torch.maximum(lo, u0[..., None]), torch.minimum(hi, u1[..., None])
        # Clip to the support before evaluating denominators. Empty pieces are
        # weighted by zero rather than extrapolating outside either tent.
        length = (right - left).clamp_min(0)
        z0 = shift - k * left
        z1 = z0 - k * length
        beta = (k * length) / z0
        stable = beta.abs() < 1e-3
        q = torch.where(stable, .5, beta)
        moment = (q + (1 - q) * torch.log1p(-q)) / q.square()
        moment = torch.where(stable, .5 + beta / 6 + beta.square() / 12 + beta.pow(3) / 20, moment)
        return (shift * length / (z0 * z1)) * (1 + slope * (left - flank + length * moment))

    numerator = integral(knots - width, knots, knots, 1 / width)
    numerator += integral(knots, knots + width, knots, -1 / width)
    negligible = (u1 - u0) < 1e-6
    denominator = torch.where(negligible, torch.ones_like(a), b - a)[..., None]
    point = (1 - (u0[..., None] - knots).abs() / width).clamp_min(0)
    return torch.where(negligible[..., None], point, numerator / denominator).float()


def native_body_key(name):
    """Map an authored PEFT body key. Never silently absorb a curvature head."""
    if not isinstance(name, str) or not name.startswith(PEFT_PREFIX):
        raise ValueError("AnyFlow 2.0 full weight needs authored EMA PEFT keys")
    remainder = name[len(PEFT_PREFIX):]
    tail = re.fullmatch(r"(.+)\.lora_([AB])\.real\.weight", remainder)
    if tail is None:
        raise ValueError(f"Unrecognized AnyFlow 2.0 factor: {name}")
    module, kind = tail.groups()
    table = {"attn.to_q": "attn.q_proj", "attn.to_k": "attn.k_proj", "attn.to_v": "attn.v_proj",
             "attn.to_out.0": "attn.out_proj", "ff.net.0.proj": "mlp.fc1", "ff.net.2": "mlp.fc2"}
    part = re.fullmatch(r"(transformer_blocks|token_refiner\.refiner_blocks)\.(\d+)\.(.+)", module)
    if part is None or part[3] not in table:
        raise ValueError(f"Unrecognized native AnyFlow 2.0 body target: {module}")
    namespace = "blocks" if part[1] == "transformer_blocks" else "token_refiner.blocks"
    return f"{namespace}.{part[2]}.{table[part[3]]}.lora_{kind}.weight"


def project_head(base_project, hidden, a, b, *, coefficients=None, chunk_tokens=256, delegated=None):
    """Add either a folded head or the authoritative full 128-basis projector.

    Only target stream rows enter this call. The full path preserves the
    basis projection (and its BF16 rounding) instead of using the split file.
    """
    if (hidden.ndim != 2 or a.ndim != 2 or b.ndim != 2 or hidden.shape[1] != a.shape[1]
            or b.shape[1] != a.shape[0] or type(chunk_tokens) is not int or chunk_tokens < 1):
        raise ValueError("AnyFlow 2.0 head factor geometry does not match the native target stream")
    a = a.to(device=hidden.device)
    b = b.to(device=hidden.device, dtype=a.dtype)
    if delegated is not None and (not isinstance(delegated, torch.Tensor) or delegated.ndim != 2
                                  or delegated.shape[0] != hidden.shape[0]):
        raise ValueError("Existing H3 output callable returned incompatible target rows")
    if hidden.shape[0] == 0:
        return base_project(hidden) if delegated is None else delegated
    outputs = []
    for offset in range(0, hidden.shape[0], chunk_tokens):
        x = hidden[offset:offset + chunk_tokens]
        native = base_project(x) if delegated is None else delegated[offset:offset + len(x)]
        if coefficients is None:
            if b.shape[0] != native.shape[-1]:
                raise ValueError("Folded AnyFlow 2.0 output does not match the native projection")
            delta = F.linear(F.linear(x.to(a.dtype), a), b)
            outputs.append(native + delta.to(native.dtype))
        else:
            basis = coefficients.to(device=x.device, dtype=a.dtype)
            out_dim = native.shape[-1]
            if basis.ndim != 1 or b.shape[0] != len(basis) * out_dim:
                raise ValueError("Authored AnyFlow 2.0 basis dimensions do not match the native projection")
            delta = F.linear(F.linear(x.to(a.dtype), a), b).unflatten(-1, (len(basis), out_dim))
            projected = torch.einsum("nkd,k->nd", native.to(a.dtype).unsqueeze(1) + delta, basis)
            outputs.append(projected.to(native.dtype))
    return torch.cat(outputs, dim=0)


def native_body_value(key, tensor):
    """Diffusers stores [up, gate], native packs [gate, up]."""
    if key.endswith(".mlp.fc1.lora_B.weight"):
        if tensor.ndim != 2 or tensor.shape[0] % 2:
            raise ValueError(f"AnyFlow 2.0 SwiGLU has uneven rows: {key}")
        up, gate = tensor.chunk(2, dim=0)
        return torch.cat((gate, up), dim=0)
    return tensor


def _pair(state, module):
    keys = tuple(module + suffix for suffix in _BODY_SUFFIXES)
    a, b = (state.get(k) for k in keys)
    if (not all(isinstance(t, torch.Tensor) and t.is_floating_point() and t.ndim == 2 for t in (a, b))
            or a.dtype != b.dtype or a.shape[0] < 1 or b.shape[1] != a.shape[0]):
        raise ValueError(f"Missing or incompatible AnyFlow 2.0 linear factors: {module}")
    return a, b


@dataclass(frozen=True)
class Release:
    mode: str
    body: dict
    heads: tuple
    metadata_warnings: tuple = ()


def _verify_heads(head_groups, mode):
    if len(head_groups) != (1 if mode == "full" else RELEASE_STEPS):
        raise ValueError("Use one authoritative basis projection or all four separate folded head files")
    expected = {module + suffix for module in NATIVE_HEADS for suffix in _BODY_SUFFIXES}
    for group in head_groups:
        if set(group) != expected:
            raise ValueError("AnyFlow 2.0 head weights must contain separate video and audio A/B pairs")
        for width, module in zip((96, 32), NATIVE_HEADS):
            a, b = _pair(group, module)
            if a.shape[1] != 5376 or b.shape[0] != width * (BASIS_COUNT if mode == "full" else 1):
                raise ValueError(f"Unexpected AnyFlow 2.0 release projection dimensions: {module}")


def load_full_release(path):
    """Load the full PyTorch EMA state without arbitrary-Pickle execution."""
    blob = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    ema = blob.get("ema") if isinstance(blob, dict) else None
    if not isinstance(ema, dict):
        raise ValueError("AnyFlow 2.0 original state must include EMA PEFT tensors")
    body, basis = {}, {}
    head_keys = {
        PEFT_PREFIX + author + f".lora_{kind}.real.weight": native + f".lora_{kind}.weight"
        for author, native in zip(AUTHOR_HEADS, NATIVE_HEADS) for kind in ("A", "B")
    }
    for key, tensor in ema.items():
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"AnyFlow 2.0 EMA contains a non-tensor value: {key}")
        if key in head_keys:
            basis[head_keys[key]] = tensor
        else:
            mapped = native_body_key(key)
            body[mapped] = native_body_value(mapped, tensor)
    _verify_heads((basis,), "full")
    return Release("full", body, (basis,))


def load_split_release(body_path, head_paths):
    from safetensors import safe_open

    if len(head_paths) != RELEASE_STEPS:
        raise ValueError("Provide the four independent AnyFlow 2.0 head files in sampling order")
    with safe_open(body_path, framework="pt", device="cpu") as f:
        body = {key: f.get_tensor(key) for key in f.keys()}
        metadata = f.metadata() or {}
    groups, warnings = [], []
    for step, path in enumerate(head_paths, 1):
        with safe_open(path, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            declared = re.search(r"\bstep (\d+)\b", meta.get("conversion", ""))
            if declared and int(declared[1]) != step:
                warnings.append(f"Slot {step}: the file declares step {declared[1]}; kept your slot order.")
            for field in ("source", "base"):
                if metadata.get(field) and meta.get(field) and metadata[field] != meta[field]:
                    warnings.append(f"Slot {step}: body/head metadata disagree on {field}; kept your selections.")
            groups.append({key: f.get_tensor(key) for key in f.keys()})
    _verify_heads(groups, "split")
    return Release("split", body, tuple(groups), tuple(warnings))


def prepare_native_body(body, weights):
    """Build native factors with lossless Q/K/V concatenation if the base fuses them."""
    modules = {key.rsplit(".lora_", 1)[0] for key in body}
    if not modules or set(body) != {module + suffix for module in modules for suffix in _BODY_SUFFIXES}:
        raise ValueError("AnyFlow 2.0 body needs complete linear pairs, not output heads or mixed payloads")
    pairs = {module: _pair(body, module) for module in modules}
    patches = dict(pairs)
    prefix = "diffusion_model."
    for module in sorted(pairs):
        if module.endswith(_QKV) and prefix + module + ".weight" not in weights:
            scope = module.rsplit(".attn.", 1)[0]
            unpacked = tuple(scope + part for part in _QKV)
            fused = scope + ".attn.qkv_proj"
            if fused in patches:
                continue
            if not all(part in pairs for part in unpacked):
                raise ValueError(f"AnyFlow 2.0 needs all Q/K/V factors on fused target {fused}")
            inputs, outputs = zip(*(pairs[part] for part in unpacked))
            if not all(t.shape[1] == inputs[0].shape[1] and t.dtype == inputs[0].dtype for t in inputs):
                raise ValueError(f"AnyFlow 2.0 Q/K/V input mismatch at {fused}")
            patches[fused] = (torch.cat(inputs), torch.block_diag(*outputs))
            for part in unpacked:
                patches.pop(part)
    converted = {}
    for module, (a, b) in patches.items():
        target = prefix + module + ".weight"
        weight = weights.get(target)
        if weight is None or tuple(weight.shape) != (b.shape[0], a.shape[1]):
            raise ValueError(f"AnyFlow 2.0 body cannot map {target} to the selected model's actual weight geometry")
        converted.update(zip((module + suffix for suffix in _BODY_SUFFIXES), (a, b)))
    return converted, {"source_linear_pairs": len(modules), "native_patch_targets": len(patches)}


def make_final_forward(layer, recipe, trace=None, *, previous_forward=None):
    """Callable for a ModelPatcher clone; no class/global monkeypatch."""
    if (getattr(layer, "pdd_steps", None) != 1 or getattr(layer, "audio_out", None) is None
            or not all(callable(getattr(layer, name, None)) for name in ("adaln_proj", "_modulate", "video_out"))):
        raise ValueError("AnyFlow 2.0 curvature deltas require separate plain video/audio output projections")
    _verify_heads(recipe.heads, recipe.mode)
    _, sigmas, times = evaluation_clocks()
    basis = (tuple(curvature_weights(track[:-1], track[1:], shift, n=BASIS_COUNT)
                   for track, shift in zip(times, RELEASE_SHIFTS)) if recipe.mode == "full" else None)

    def forward(x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids):
        step = release_step(sigma, sample_sigmas)
        factors = recipe.heads[0 if basis is not None else step]
        delegated = None
        if previous_forward is not None:
            delegated = previous_forward(x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids)
            if (not isinstance(delegated, (tuple, list)) or len(delegated) != 2
                    or not all(isinstance(y, torch.Tensor) for y in delegated)):
                raise ValueError("Existing H3 output callable must return both video and audio")
        shift, scale = layer.adaln_proj(t_emb)
        result = []
        for stream, (module, projection, segment) in enumerate(zip(
                NATIVE_HEADS, (layer.video_out, layer.audio_out), (video_seg, audio_seg))):
            a, b = _pair(factors, module)
            hidden = layer._modulate(x, shift, scale, segment)
            result.append(project_head(projection, hidden, a, b,
                                       coefficients=None if basis is None else basis[stream][step],
                                       delegated=None if delegated is None else delegated[stream]))
        if trace is not None:
            trace({"step": step + 1, "mode": recipe.mode,
                   "video_sigma_interval": sigmas[0][step:step + 2].tolist(),
                   "audio_sigma_interval": sigmas[1][step:step + 2].tolist(),
                   "target_rows": [int(y.shape[0]) for y in result]})
        return result

    forward.anyflow2_delegates_previous = previous_forward is not None
    return forward


def bind_release(model, av_latent, recipe, trace=None):
    """Bind one opt-in release recipe without mutating the source MODEL."""
    import comfy.lora
    from .h3_lora_compat_advanced import build_minimax_h3_lora_key_map
    from .sampling import setup_dual_clock_sampling

    output_path = "diffusion_model.final_layer.forward"
    final_layer = model.get_model_object("diffusion_model.final_layer")
    previous = model.get_model_object(output_path)
    if not callable(previous):
        raise ValueError("The selected H3 model has no callable final projection")
    try:
        from comfy.ldm.minimax import model as core_h3
    except ImportError:
        core_h3 = None
    # Preserve the verified native chunked math for stock Core. For a custom
    # callable, keep its effective projection and add the selected correction.
    # This selects a route, not a class/name admission check.
    stock = getattr(getattr(core_h3, "FinalLayer", None), "forward", None)
    code = getattr(stock, "__code__", None)
    native = (code is not None and getattr(previous, "__self__", None) is final_layer
              and getattr(previous, "__func__", None) is stock
              and getattr(code, "co_qualname", getattr(stock, "__qualname__", None)) == "FinalLayer.forward"
              and Path(code.co_filename).resolve() == Path(core_h3.__file__).resolve())
    forward = make_final_forward(final_layer, recipe, trace, previous_forward=None if native else previous)
    weights = model.model.state_dict()
    state, coverage = prepare_native_body(recipe.body, weights)
    key_map, _ = build_minimax_h3_lora_key_map(model.model)
    patches = comfy.lora.load_lora(state, key_map, log_missing=False)
    if len(patches) != coverage["native_patch_targets"]:
        raise ValueError("Core did not parse every native AnyFlow 2.0 body target")
    patched, sampler, _ = setup_dual_clock_sampling(model, av_latent, RELEASE_STEPS, *RELEASE_SHIFTS)
    if set(patched.add_patches(patches, 1.0)) != set(patches):
        raise ValueError("Core did not register every native AnyFlow 2.0 body target")
    patched.add_object_patch(output_path, forward)
    return patched, sampler, evaluation_clocks()[1][0], coverage
