"""Pixel ownership for outpainting; no sampling, color transform or audio generation."""
from __future__ import annotations

import torch

from .video_outpaint_plan import validate_outpaint_plan


def composite_masked_rgb(source: torch.Tensor, candidate: torch.Tensor, alpha: torch.Tensor):
    """Explicit pixel ownership for irregular repairs, never a latent-mask guarantee."""
    if (source.ndim != 4 or source.shape[-1] != 3 or source.shape != candidate.shape
            or alpha.shape != source.shape[:-1] or source.device != candidate.device
            or source.device != alpha.device or source.dtype != candidate.dtype
            or alpha.dtype != source.dtype or not source.is_floating_point()):
        raise ValueError("masked composite requires matching RGB frames and one alpha plane per frame")
    if (not torch.isfinite(source).all() or not torch.isfinite(candidate).all()
            or not torch.isfinite(alpha).all() or torch.any((alpha < 0) | (alpha > 1))):
        raise ValueError("masked composite requires finite RGB and alpha within 0..1")
    weight = alpha.unsqueeze(-1)
    # Choosing the exact owner at the endpoints avoids round-off and preserves
    # untouched source bytes when the result is later quantized losslessly.
    return torch.where(weight == 0, source, torch.where(weight == 1, candidate, torch.lerp(source, candidate, weight)))


def composite_outpaint_frames(source: torch.Tensor, candidate: torch.Tensor, plan: dict, *, start_frame: int = 0):
    """Return one bounded chunk with exact source RGB/auxiliary channels restored.

    Timestamps/audio are handled by the file finalizer, not inferred from tensor length.
    Neither input tensor is mutated. A candidate must already be mapped to output space.
    """
    checked = validate_outpaint_plan(plan)
    metadata = checked["source"]
    output = checked["output"]
    if isinstance(start_frame, bool) or not isinstance(start_frame, int) or start_frame < 0:
        raise ValueError("start_frame must be a nonnegative integer")
    if not isinstance(source, torch.Tensor) or source.ndim != 4 or source.shape[-1] < 3:
        raise ValueError("source must be IMAGE [N,H,W,C>=3]")
    count, height, width, channels = source.shape
    if count < 1 or start_frame + count > metadata["frames"]:
        raise ValueError("source chunk is empty or exceeds the original frame range")
    if (width, height) != (metadata["width"], metadata["height"]):
        raise ValueError("source chunk geometry differs from the source-bound plan")
    if not isinstance(candidate, torch.Tensor) or tuple(candidate.shape) != (count, output["height"], output["width"], channels):
        raise ValueError("candidate must match the chunk count, output geometry and source channels")
    if source.dtype != candidate.dtype or source.device != candidate.device:
        raise ValueError("source/candidate dtype and device must match without implicit conversion")
    if not torch.isfinite(source).all() or not torch.isfinite(candidate).all():
        raise ValueError("source/candidate contain non-finite pixels")
    x0, y0, x1, y1 = output["source_rect"]
    result = candidate.clone()
    result[:, y0:y1, x0:x1, :] = source
    return result, {
        "schema": "t8.h3.video_outpaint.pixel_preservation/v1",
        "plan_sha256": checked["plan_sha256"],
        "start_frame": start_frame,
        "stop_frame": start_frame + count,
        "source_exact_before_encoding": torch.equal(result[:, y0:y1, x0:x1, :], source),
        "source_resized": False,
        "input_mutated": False,
        "lossy_encoded_pixel_equality_claimed": False,
        "audio_processed": False,
        "color_match_applied": False,
    }
