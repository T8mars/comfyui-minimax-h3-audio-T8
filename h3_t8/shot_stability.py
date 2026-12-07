"""Cut/flash-aware dispatch to the stock and existing T8 RGB processors."""

import json
import math

import torch

from .frame_grid import FPS
from .masked_color_stabilize import stabilize_masked_color
from .reframe import _images, _mask


ROUTES = ("bypass", "core_deflicker", "paired_color", "first_frame", "core_then_paired")
CORE_ROUTES = ("core_deflicker", "core_then_paired")
PAIRED_ROUTES = ("paired_color", "core_then_paired")


def _interval(row, count, label):
    if (not isinstance(row, list) or len(row) != 2 or any(type(x) is not int for x in row)
            or not 0 <= row[0] < row[1] <= count):
        raise ValueError(f"{label} must be a nonempty half-open [start, end) frame range in 0..{count}")
    return tuple(row)


def shot_spans(plan_text, count):
    try:
        plan = json.loads(plan_text)
    except (TypeError, ValueError) as exc:
        raise ValueError("Shot plan must be JSON with shots and optional protect ranges") from exc
    if (not isinstance(plan, dict) or set(plan) - {"shots", "protect"}
            or not isinstance(plan.get("shots"), list) or not isinstance(plan.get("protect", []), list)):
        raise ValueError("Shot plan needs a shots array and optional protect array")
    protected = [_interval(x, count, "Protected flash") for x in plan.get("protect", [])]
    if any(a[1] > b[0] for a, b in zip(protected, protected[1:])):
        raise ValueError("Protected flash ranges must be ordered and must not overlap")
    shots = []
    cursor = 0
    for row in plan["shots"] or [{"start": 0, "end": count, "mode": "bypass"}]:
        if not isinstance(row, dict) or set(row) != {"start", "end", "mode"} or row["mode"] not in ROUTES:
            raise ValueError("Each shot needs start, end, and mode: " + ", ".join(ROUTES))
        start, end = _interval([row["start"], row["end"]], count, "Shot")
        if start != cursor:
            raise ValueError("Shots must be in order, cover every frame and must not overlap")
        shots.append((start, end, row["mode"]))
        cursor = end
    if cursor != count:
        raise ValueError(f"Last shot must end at {count}; the source tail cannot be discarded")
    spans = []
    for start, end, mode in shots:
        edges = sorted({start, end, *(k for span in protected for k in span if start < k < end)})
        for a, b in zip(edges, edges[1:]):
            locked = any(x <= a < y for x, y in protected)
            spans.append((a, b, "bypass" if locked else mode, locked))
    return spans


def _native_deflicker(optical_flow, frames, guide, strength, threshold, direction):
    try:
        from comfy_extras.nodes_video_deflicker import VideoDeflicker
    except ImportError as exc:
        raise RuntimeError("This Core does not provide the native Video Deflicker; "
                           "use a color-only shot or update Core") from exc
    return VideoDeflicker.execute(
        optical_flow, frames, strength=strength, direction=direction, threshold=threshold, guide=guide
    ).result[0]


def stabilize_shots(images, plan_json, *, fps=FPS, guide_frames=None, color_mask=None,
                    optical_flow=None, flow_uses_guide=False, core_strength=1.0,
                    core_threshold=.1, core_direction="bidirectional", color_strength=1.0):
    if type(fps) not in (int, float) or fps != FPS:
        raise ValueError("Shot stability needs a staged 24 fps timeline; no retiming is performed")
    for value, limit, name in ((core_strength, 100, "Core strength"), (core_threshold, 1, "Core threshold"),
                               (color_strength, 1, "Color strength")):
        if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= limit:
            raise ValueError(f"{name} must be finite and inside [0, {limit}]")
    if core_direction not in ("forward", "bidirectional") or type(flow_uses_guide) is not bool:
        raise ValueError("Choose forward/bidirectional Core direction and a boolean flow guide switch")
    frames = _images(images, "source frames")
    count, height, width, _ = frames.shape
    spans = shot_spans(plan_json, count)
    active = {mode for _, _, mode, _ in spans}
    needs_core = bool(core_strength and any(mode in CORE_ROUTES and b - a > 1 for a, b, mode, _ in spans))
    needs_color = bool(color_strength and (active.intersection(PAIRED_ROUTES) or "first_frame" in active))
    needs_guide = (needs_core and flow_uses_guide) or bool(color_strength and active.intersection(PAIRED_ROUTES))
    if needs_guide and guide_frames is None:
        raise ValueError("The selected operation needs a same-timeline guide IMAGE with matching raster")
    if needs_core and optical_flow is None:
        raise ValueError("Connect a native OPTICAL_FLOW model for Core deflicker spans")
    guide = _images(guide_frames, "paired guide", exact_shape=frames.shape) if guide_frames is not None and (
        needs_guide or needs_color and "first_frame" in active) else None
    if needs_color:
        mask = torch.ones((1, height, width), dtype=frames.dtype) if color_mask is None else color_mask
        mask_count = 1 if getattr(mask, "ndim", 0) == 3 and len(mask) == 1 else count
        mask = _mask(mask, (mask_count, height, width), "local color mask")
    else:
        mask = None
    out = frames.clone() if needs_core or needs_color else frames
    rows = []
    for start, end, route, locked in spans:
        part = frames[start:end]
        result = part
        steps = []
        reference_frame = None
        if route in CORE_ROUTES and core_strength and end - start > 1:
            result = _native_deflicker(optical_flow, part, guide[start:end] if flow_uses_guide else None,
                                       core_strength, core_threshold, core_direction)
            result = _images(result, "native Core result", exact_shape=part.shape)
            steps.append("Core.VideoDeflicker")
        if route in (*PAIRED_ROUTES, "first_frame") and color_strength:
            p_mask = mask if len(mask) == 1 else mask[start:end]
            # Hold the first usable frame of this uninterrupted span, not of the whole edit.
            visible = torch.where(p_mask.flatten(1).sum(dim=1) > 0)[0]
            if len(visible):
                index = int(visible[0])
                if route in PAIRED_ROUTES:
                    paired = guide[start:end]
                    reference = paired[index:index + 1]
                else:
                    ref_source = guide if guide is not None else frames
                    reference = ref_source[start + index:start + index + 1]
                    paired = reference.expand(end - start, -1, -1, -1)
                result, raw = stabilize_masked_color(
                    result, paired, p_mask, reference, source_reference_frame=index, strength=color_strength,
                    follow_source_lighting=route in PAIRED_ROUTES, stabilize_chroma=True, detail_source="generated",
                )
                if json.loads(raw)["applied"]:
                    steps.append("T8.MaskedColorStabilize")
                    reference_frame = start + index
        if steps:
            out[start:end] = result
        rows.append(dict(start=start, end=end, mode=route, protected=locked, applied=steps,
                         color_reference_frame=reference_frame))
    summary = dict(native_frames=count, native_raster=[width, height], fps=FPS, spans=rows,
                   original_frames_in_guard_unchanged=True, temporal_processing_crosses_cuts=False,
                   color_uses_only_masked_pixels=True, frame_retiming=False, detail_recovery_claim=False,
                   settings=dict(core_strength=core_strength, core_threshold=core_threshold,
                                 core_direction=core_direction, flow_uses_guide=flow_uses_guide,
                                 color_strength=color_strength))
    return out, summary
