"""Branch-local relative Q-Norm gain for H3 main blocks. No donor or checkpoint writes."""

import hashlib
import json
import logging
import math
import re

import torch

KEY = "t8.h3.motion_qnorm.v1"
RATIOS = (
    1.18078,
    1.19151,
    1.22380,
    1.14313,
    1.18194,
    1.18271,
    1.11981,
    1.16305,
    1.20011,
    1.28549,
    1.26496,
    1.25192,
    1.30516,
    1.22057,
    1.24336,
    1.11178,
    1.46544,
    1.63083,
    1.70098,
    0.98628,
)
FLASH_ANCHORS = "a2ee70e9186375e0ba533f3b1a96fb582f3f117a520f60d3a143d4a9ae686a28"
BAKED_Q = "4b04b7bbffe7d59db2225b5d7db1465c58163a0e69730c4b91222ace6f885eda"
PROFILE = hashlib.sha256(json.dumps(RATIOS).encode()).hexdigest()
PREFIX = "diffusion_model.blocks."
SUFFIX = "attn.q_norm.weight"
PROFILES = ("source_curve", "soft_peaks_experimental")


def _signature(model, blocks, indices, fields):
    h = hashlib.sha256()
    for i in indices:
        for field in fields:
            key = f"{PREFIX}{i}.{field}.weight"
            backup = getattr(model, "backup", {}).get(key)
            if backup is not None and hasattr(backup, "weight"):
                value = backup.weight
            else:
                obj = blocks[i]
                for name in field.split(".") + ["weight"]:
                    obj = getattr(obj, name, None)
                value = obj
            if not isinstance(value, torch.Tensor) or value.is_meta or value.ndim != 1:
                return None
            h.update(
                value.detach()
                .to(device="cpu", dtype=torch.float32)
                .contiguous()
                .numpy()
                .astype("<f4", copy=False)
                .tobytes()
            )
    return h.hexdigest()


def _interval(text):
    m = re.fullmatch(r"(\d+)(?:-(\d+))?", text.strip())
    if not m:
        raise ValueError(f"Invalid block range: {text!r}")
    a, b = int(m[1]), int(m[2] or m[1])
    if a > b:
        raise ValueError("Block range must increase")
    return a, b


def _mapping(model, blocks, manual):
    n = len(blocks)
    if manual.strip():
        out, used = {}, set()
        for pair in manual.split(","):
            if pair.count(":") != 1:
                raise ValueError("Use physical:source, for example 27-46:30-49")
            (a, b), (c, d) = map(_interval, pair.split(":"))
            if b >= n or c < 30 or d > 49 or b - a != d - c:
                raise ValueError(
                    f"Invalid physical/source block range for {n} blocks: {pair}"
                )
            for i, j in zip(range(a, b + 1), range(c, d + 1)):
                if i in out or j in used:
                    raise ValueError("Duplicate physical/source block in map")
                out[i] = j
                used.add(j)
        return out, "explicit_physical_to_source"
    if n == 50:
        return {i: i for i in range(30, 50)}, "50_main_blocks"
    if (
        n == 47
        and _signature(model, blocks, range(47), ("attn.k_norm", "norm1", "norm2"))
        == FLASH_ANCHORS
    ):
        return {i: i + 3 for i in range(27, 47)}, "47_verified_anchors_drop_6_21_22"
    return {}, "unknown_topology"


def _materialize_deferred(model, *unused):
    """Core's fused RoPE reads the parameter, not RMSNorm.forward. Resolve only its deferred tiny weights.

    Resident patches are already correct. For deferred ones the native patcher owns backup,
    precision/rounding and restoration; preserve unrelated wrapper functions and Q patches.
    """
    records = model.get_attachment(KEY) or ()
    for key in {layer["key"] for rec in records for layer in rec["layers"]}:
        mod = model.get_model_object(key.rsplit(".", 1)[0])
        funcs = getattr(mod, "weight_function", ())

        def owned(f):
            return (
                getattr(f, "is_lowvram_patch", False)
                and getattr(f, "key", None) == key
                and getattr(f, "patches", None) is model.patches
            )

        deferred = getattr(mod, "weight_lowvram_function", None)
        if not owned(deferred) and not any(owned(f) for f in funcs):
            continue
        # Native low VRAM creates the deferred owner from the pristine weight when evicting it.
        # When a dynamic reload retained a backup, start from that original, never scale twice.
        backup = model.backup.get(key)
        if backup is not None:
            import comfy.utils

            comfy.utils.set_attr_param(model.model, key, backup.weight)
        model.patch_weight_to_device(key, device_to=mod.weight.device)
        if any(owned(f) for f in funcs):
            mod.weight_function = [f for f in funcs if not owned(f)]
        if owned(deferred):
            mod.weight_lowvram_function = None


def apply_motion(
    model, strength=0.5, profile="source_curve", block_map="", allow_stack=False
):
    strength = float(strength)
    if not math.isfinite(strength):
        raise ValueError("motion strength must be finite")
    if profile not in PROFILES:
        raise ValueError(f"Unknown motion profile: {profile}")
    report = dict(
        schema=KEY,
        profile=profile,
        strength=strength,
        source_curve_sha256=PROFILE,
        layers=[],
        warnings=[],
    )

    def done(result, status):
        report["status"] = status
        if report["warnings"]:
            logging.warning("[T8 Motion Q-Norm] %s", "; ".join(report["warnings"]))
        return result, json.dumps(
            report, ensure_ascii=False, sort_keys=True, allow_nan=False
        )

    if strength == 0:
        return done(model, "bypass_zero")
    history = model.get_attachment(KEY) or ()
    if history and not allow_stack:
        report["warnings"].append(
            "This branch already carries Motion Q-Norm. Enable allow_stack to multiply again."
        )
        return done(model, "bypass_already_applied")
    trunk = model.get_model_object("diffusion_model")
    blocks = getattr(trunk, "blocks", ())
    mapping, evidence = _mapping(model, blocks, block_map)
    report.update(
        mapping=evidence, physical_blocks=len(blocks), prior_applications=len(history)
    )
    if not mapping:
        report["warnings"].append(
            "Cannot map these main blocks to source blocks 30–49. MODEL unchanged; supply an explicit block_map to try."
        )
        return done(model, "bypass_unmapped")
    if (
        len(blocks) == 50
        and _signature(model, blocks, range(30, 50), ("attn.q_norm",)) == BAKED_Q
    ):
        report["warnings"].append(
            "The source curve is already baked into this Q profile."
        )
        if not allow_stack:
            return done(model, "bypass_baked_profile")
    for physical, logical in sorted(mapping.items()):
        attn = getattr(blocks[physical], "attn", None)
        w = getattr(getattr(attn, "q_norm", None), "weight", None)
        if w is None:
            report["warnings"].append(
                f"Block {physical} has no main attention Q-Norm weight; skipped."
            )
            continue
        if w.ndim != 1 or w.numel() != getattr(attn, "head_dim", w.numel()):
            raise ValueError(
                f"Block {physical}: Q-Norm shape {tuple(w.shape)} does not match attention head dimension"
            )
        r = RATIOS[logical - 30]
        gain = 1.0 + strength * (r - 1.0) * (
            0.5 if profile == PROFILES[1] and logical in (46, 47, 48) else 1.0
        )
        if not math.isfinite(gain) or gain <= 0:
            raise ValueError(
                f"Block {logical}: selected strength produces nonpositive/nonfinite gain"
            )
        key = f"{PREFIX}{physical}.{SUFFIX}"
        report["layers"].append(
            dict(
                physical=physical,
                source=logical,
                gain=gain,
                key=key,
                upstream_weight_patches=len(getattr(model, "patches", {}).get(key, ())),
            )
        )
    if not report["layers"]:
        return done(model, "bypass_no_q_weights")
    out = model.clone()
    for row in report["layers"]:
        key = row["key"]
        # Native strength_model scales the effective weight at this exact position in the user's stack.
        # No diffusion matrix is copied here. Zero delta is ignored at strength_patch=0.
        accepted = out.add_patches(
            {key: (torch.zeros((), dtype=torch.float32),)}, 0.0, row["gain"]
        )
        if key not in accepted:
            raise ValueError(
                f"Core could not register the selected Q-Norm parameter: {key}"
            )
    combined = {}
    for rec in (*history, report):
        for row in rec["layers"]:
            k = str(row["physical"])
            combined[k] = combined.get(k, 1.0) * row["gain"]
    report["cumulative_node_gains"] = combined
    out.set_attachments(KEY, (*history, dict(report)))
    if not history:
        from comfy.patcher_extension import CallbacksMP

        out.add_callback_with_key(CallbacksMP.ON_LOAD, KEY, _materialize_deferred)
        out.add_callback_with_key(CallbacksMP.ON_PRE_RUN, KEY, _materialize_deferred)
    return done(out, "applied")
