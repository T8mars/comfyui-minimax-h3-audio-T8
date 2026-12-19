"""A single H3 latent-cell transform for samples and spatial companions.

Legacy pipelines can opt out by not attaching a plan. In particular, unrelated
reference prompts do not become canvas-registered controls implicitly.
"""

from __future__ import annotations

from hashlib import sha256
import json
import math

import torch
import torch.nn.functional as F
import comfy.nested_tensor

PLAN = "t8_h3_spatial_pending"
APPLIED = "t8_h3_spatial_applied"
SCHEMA = "t8.h3.spatial.v1"
CELL = 16
MODES = ("resize", "crop", "pad")


def video_audio(samples, label="samples"):
    if getattr(samples, "is_nested", False):
        from .latent_upscale import _nested_parts

        video, audio = _nested_parts(samples, label)
        if not audio.numel() or not audio.is_floating_point() or audio.shape[0] != video.shape[0]:
            raise ValueError(f"{label} 需要与视频同批次的非空浮点音频 latent")
    elif isinstance(samples, torch.Tensor) and samples.ndim == 5:
        video, audio = samples, None
    else:
        raise ValueError(f"{label} 必须是 H3 纯视频 [B,C,T,H,W] 或 Nested AV")
    if not video.numel() or not video.is_floating_point():
        raise ValueError(f"{label} 需要非空浮点视频 latent")
    return video, audio


def repack(video, audio):
    return video if audio is None else comfy.nested_tensor.NestedTensor((video, audio))


def _seal(data):
    return sha256(
        json.dumps(
            data, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _hw(value, label):
    if (
        not isinstance(value, (tuple, list))
        or len(value) != 2
        or any(type(x) is not int or x < 1 for x in value)
    ):
        raise ValueError(f"{label} 需要正整数 H/W 网格")
    return tuple(value)


def _round_fraction(n, den):
    return (2 * n + den) // (2 * den)


def _offset(delta, anchor):
    return min(delta, max(0, math.floor(delta * anchor + 0.5)))


def make_plan(source_hw, target_hw, mode, anchor_x=0.5, anchor_y=0.5):
    sh, sw = _hw(source_hw, "source")
    th, tw = _hw(target_hw, "target")
    if th % 2 or tw % 2:
        raise ValueError("H3 目标尺寸必须为 32 像素对齐（偶数 latent 网格）")
    if mode not in MODES:
        raise ValueError("未知空间变换模式")
    anchors = (float(anchor_x), float(anchor_y))
    if not all(math.isfinite(a) and 0.0 <= a <= 1.0 for a in anchors):
        raise ValueError("空间锚点必须是 0–1")
    ax, ay = anchors
    ch, cw = sh, sw
    dh, dw = th, tw
    if mode == "crop":
        if sw * th > tw * sh:
            cw = max(1, _round_fraction(sh * tw, th))
        else:
            ch = max(1, _round_fraction(sw * th, tw))
    if mode == "pad":
        if sw * th > tw * sh:
            dh = max(1, _round_fraction(sh * tw, sw))
        else:
            dw = max(1, _round_fraction(sw * th, sh))
    cy, cx = _offset(sh - ch, ay), _offset(sw - cw, ax)
    dy, dx = _offset(th - dh, ay), _offset(tw - dw, ax)
    plan = {
        "schema": SCHEMA,
        "mode": mode,
        "source_hw": [sh, sw],
        "target_hw": [th, tw],
        "source_yxhw": [cy, cx, ch, cw],
        "content_yxhw": [dy, dx, dh, dw],
        "anchor_xy": [ax, ay],
        "units": "latent_cells_pixel_stride_16",
    }
    return {**plan, "sha256": _seal(plan)}


def checked(plan):
    if not isinstance(plan, dict) or plan.get("schema") != SCHEMA:
        raise ValueError("没有可核对的 H3 空间计划")
    try:
        canonical = make_plan(
            plan.get("source_hw"),
            plan.get("target_hw"),
            plan.get("mode"),
            *plan.get("anchor_xy", []),
        )
    except (TypeError, ValueError):
        raise ValueError("H3 空间计划已损坏") from None
    if canonical != plan:
        raise ValueError("H3 空间计划已改变")
    return canonical


def attach_plan(latent, target_width, target_height, mode, anchor_x=0.5, anchor_y=0.5):
    if not isinstance(latent, dict) or "samples" not in latent:
        raise ValueError("需要 LATENT 输入")
    if (
        type(target_width) is not int
        or type(target_height) is not int
        or min(target_width, target_height) < 32
        or target_width % 32
        or target_height % 32
    ):
        raise ValueError("目标宽高必须是 32 的正整数倍")
    video, _ = video_audio(latent["samples"])
    plan = make_plan(
        tuple(video.shape[-2:]),
        (target_height // CELL, target_width // CELL),
        mode,
        anchor_x,
        anchor_y,
    )
    return {**{k: v for k, v in latent.items() if k != APPLIED}, PLAN: plan}, plan


def pending(latent, video):
    if PLAN not in latent:
        return None
    plan = checked(latent[PLAN])
    if tuple(video.shape[-2:]) != tuple(plan["source_hw"]):
        raise ValueError("空间计划的原网格和实际视频 latent 不一致")
    return plan


def explicit_geometry(video, plan):
    _, _, ch, cw = plan["source_yxhw"]
    _, _, h, w = plan["content_yxhw"]
    th, tw = plan["target_hw"]
    sy, sx = h / ch, w / cw
    sh, sw = video.shape[-2:]
    return {
        "source_height": sh * CELL,
        "source_width": sw * CELL,
        "output_height": th * CELL,
        "output_width": tw * CELL,
        "output_latent_height": th,
        "output_latent_width": tw,
        "effective_scale": math.sqrt(sx * sy),
        "scale_x": sx,
        "scale_y": sy,
        "anisotropy": max(sx, sy) / min(sx, sy),
        "output_pixels": th * tw * CELL**2,
        "spatial_plan_sha256": plan["sha256"],
        "spatial_plan": plan,
        "size_mode": "explicit_spatial_plan",
        "aspect_policy": plan["mode"],
        "scale_is_content_not_padded_canvas": True,
    }


def crop_source(value, plan, unit=1):
    y, x, h, w = (v * unit for v in plan["source_yxhw"])
    return value[..., y : y + h, x : x + w]


def pad_content(value, plan, unit=1, fill=0.0):
    y, x, h, w = (v * unit for v in plan["content_yxhw"])
    th, tw = (v * unit for v in plan["target_hw"])
    if tuple(value.shape[-2:]) != (h, w):
        raise ValueError(
            f"实际放大器内容网格 {tuple(value.shape[-2:])} 与计划 {(h, w)} 不一致"
        )
    if (y, x, h, w) == (0, 0, th, tw):
        return value
    canvas = value.new_full((*value.shape[:-2], th, tw), fill)
    canvas[..., y : y + h, x : x + w] = value
    return canvas


def transform(value, plan, *, unit=1, mask=False, pad_fill=0.0):
    if not isinstance(value, torch.Tensor) or value.ndim < 2:
        raise ValueError("空间输入至少需要两个空间轴")
    if tuple(value.shape[-2:]) != tuple(v * unit for v in plan["source_hw"]):
        raise ValueError(f"空间输入 {tuple(value.shape[-2:])} 不属于计划的原画布")
    x = crop_source(value, plan, unit)
    h, w = (v * unit for v in plan["content_yxhw"][-2:])
    if tuple(x.shape[-2:]) != (h, w):
        axes = x.shape[:-2]
        work = x.reshape(-1, 1, *x.shape[-2:])
        dtype = work.dtype
        if not work.is_floating_point():
            work = work.float()
        if mask:
            y = F.interpolate(work, size=(h, w), mode="nearest-exact")
        else:
            y = F.interpolate(work, size=(h, w), mode="bilinear", align_corners=False)
        x = y.reshape(*axes, h, w).to(dtype)
    return pad_content(x, plan, unit, pad_fill)


def transform_mask(mask, plan, *, pad_fill=1.0):
    if not isinstance(mask, torch.Tensor) or mask.ndim < 2:
        raise ValueError("空间计划需要实际的平面 noise/control mask")
    shape = tuple(mask.shape[-2:])
    source = tuple(plan["source_hw"])
    pixels = tuple(n * CELL for n in source)
    if shape == pixels:
        return transform(
            mask, plan, unit=CELL, mask=True, pad_fill=pad_fill
        ), "planned_pixel_nearest_exact"
    if shape == (1, 1) and shape != source:
        mask = mask.expand(*mask.shape[:-2], *source)
    return transform(
        mask, plan, mask=True, pad_fill=pad_fill
    ), "planned_latent_nearest_exact"


def nested_mask_parts(value):
    """Native SetLatentNoiseMask may use [frames,1,H,W], unlike 5D video samples."""
    if not getattr(value, "is_nested", False):
        raise ValueError("noise_mask must be a nested H3 video/audio tensor")
    parts = tuple(value.unbind())
    if len(parts) != 2 or not all(isinstance(part, torch.Tensor) for part in parts):
        raise ValueError("noise_mask must contain exactly video and audio tensors")
    return parts


def resized_noise_mask(latent, audio, plan, height, width, video_shape):
    mask = latent.get("noise_mask")
    if mask is None:
        return None, "absent"
    nested = getattr(mask, "is_nested", False)
    if nested != (audio is not None):
        raise ValueError("noise_mask 的纯视频 / Nested AV 结构与 samples 不一致")
    if nested:
        video_mask, audio_mask = nested_mask_parts(mask)
    else:
        video_mask, audio_mask = mask, None
    if not isinstance(video_mask, torch.Tensor) or not 2 <= video_mask.ndim <= 5:
        raise ValueError("Video noise_mask must be a spatial tensor of rank 2 through 5")
    for part in (video_mask, audio_mask):
        if part is not None and (not part.numel() or not torch.isfinite(part).all()):
            raise ValueError("H3 noise_mask is empty or contains NaN or Inf")
    if plan is not None:
        resized, status = transform_mask(video_mask, plan)
    else:
        from .latent_upscale import _resize_mask_tensor

        resized, status = _resize_mask_tensor(
            video_mask, video_shape[-1], video_shape[-2], width, height
        )
    return repack(resized, audio_mask), status


def finish(latent, video, audio, plan, mask):
    output = dict(latent)
    output["samples"] = repack(video, audio)
    if mask is not None:
        output["noise_mask"] = mask
    if plan is not None:
        output.pop(PLAN, None)
        output[APPLIED] = plan
    elif APPLIED in output:
        # A second unplanned resize must not carry an outdated geometry proof.
        output.pop(APPLIED)
    return output


def applied(latent):
    plan = checked(latent.get(APPLIED))
    video, _ = video_audio(latent["samples"])
    if tuple(video.shape[-2:]) != tuple(plan["target_hw"]):
        raise ValueError("空间计划回执与二采实际网格不符")
    return plan


def conditioning_for_plan(positive, plan, *, canvas_refs=False):
    if not isinstance(positive, list):
        raise ValueError("需要有效的 CONDITIONING 列表")
    output = []
    count = dict(keyframes=0, canvas_references=0, independent_references=0)
    for entry in positive:
        if (
            not isinstance(entry, (tuple, list))
            or len(entry) != 2
            or not isinstance(entry[1], dict)
        ):
            raise ValueError("无效的 CONDITIONING 条目")
        text, original = entry
        if original.get(APPLIED) is not None:
            raise ValueError("此条件已有应用的空间变换，请连接原始条件防止重复变换")
        md = dict(original)
        for key in ("minimax_keyframes", "minimax_refs"):
            if key not in md or md[key] is None:
                continue
            rows = []
            for row in md[key]:
                item = dict(row)
                tensor = item.get("latent")
                if tensor is not None and (
                    key == "minimax_keyframes"
                    or item.get("kind") in {"image", "video", "video_audio"}
                ):
                    if key == "minimax_keyframes" or canvas_refs:
                        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 5:
                            raise ValueError("视频端点或空间参考必须是 [B,C,T,H,W]")
                        if key == "minimax_refs" and (
                            item.get("latent_h"),
                            item.get("latent_w"),
                        ) != tuple(tensor.shape[-2:]):
                            raise ValueError("参考图自身声明的空间记录与张量不一致")
                        item["latent"] = transform(tensor, plan)
                        if key == "minimax_refs":
                            item["latent_h"], item["latent_w"] = plan["target_hw"]
                            count["canvas_references"] += 1
                        else:
                            count["keyframes"] += 1
                    else:
                        count["independent_references"] += 1
                rows.append(item)
            md[key] = rows
        md[APPLIED] = plan["sha256"]
        output.append([text, md])
    return output, count


def conditioning_applied(positive, plan):
    """Untagged conditioning may already be rebuilt at high resolution."""
    tags = [entry[1].get(APPLIED) for entry in positive]
    if all(tag is None for tag in tags):
        return False
    if plan is None or not all(tag == plan["sha256"] for tag in tags):
        raise ValueError("二采条件没有统一使用本次空间计划")
    return True


def ensure_conditioning(positive, plan):
    if positive is None:
        return None
    if not conditioning_applied(positive, plan):
        return conditioning_for_plan(positive, plan)[0]
    from .learned_latent_upscale_advanced import _validate_conditioning_spatial_contract

    _validate_conditioning_spatial_contract(positive, *plan["target_hw"])
    return positive
