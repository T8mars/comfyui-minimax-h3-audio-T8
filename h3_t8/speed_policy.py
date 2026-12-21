"""Isolated two-grid SPEED experiment. A flat coarse prediction may stay coarse one more step."""
from __future__ import annotations

import math
import torch


def move_boundary(segment, next_segment, transition, full_sigmas):
    from .speed_advanced import align_sigma, kappa
    old = int(transition["step_index"])
    if next_segment["nfe"] < 2 or next_segment["start_step"] != old + 1:
        raise ValueError("Need another step after the proposed switch")
    sigma = float(full_sigmas[old+1])
    ratio = float(transition["ratio"])
    aligned = align_sigma(sigma, ratio)
    if not 0. < sigma < aligned < 1.:
        raise ValueError("Invalid aligned switch")
    first = dict(segment, end_step=old+1, nfe=segment["nfe"]+1, sigmas=[*segment["sigmas"], sigma])
    last = dict(next_segment, start_step=old+2, nfe=next_segment["nfe"]-1,
                sigmas=[aligned, *next_segment["sigmas"][2:]])
    change = dict(transition, step_index=old+1, sigma=sigma, aligned_sigma=aligned,
                  kappa=kappa(sigma, ratio), planned_step=old)
    return first, last, change


class DetailProbe:
    """Use the latest observed denoised video, never the mixed AUDIO suffix or raw noisy x."""
    def __init__(self, video, threshold):
        self.shape = tuple(video.shape)
        if type(threshold) not in (float, int) or not math.isfinite(threshold) or threshold <= 0:
            raise ValueError("Expected a finite positive detail threshold")
        self.threshold = threshold
        self.score = None

    def callback(self, index, prediction, state, total):
        if index != total-1:
            return
        if getattr(prediction, "is_nested", False):
            parts = prediction.unbind()
            if len(parts) != 2 or tuple(parts[0].shape) != self.shape:
                return
            prediction = parts[0]
        if not isinstance(prediction, torch.Tensor):
            return
        n = math.prod(self.shape)
        if prediction.numel() < n:
            return
        x = prediction.reshape(-1)[:n].reshape(self.shape).float()
        if min(x.shape[-2:]) < 2:
            return
        # Alternating local differences, normalized by channel power.
        energy = x.square().mean().clamp_min(1e-8)
        dx = x.diff(dim=-1).square().mean()
        dy = x.diff(dim=-2).square().mean()
        self.score = float(((dx+dy) / (2*energy)).sqrt())

    def delay(self):
        return self.score is not None and math.isfinite(self.score) and self.score < self.threshold

    def report(self):
        return dict(detail_rms_ratio=self.score if self.score is not None and math.isfinite(self.score) else None,
                    threshold=self.threshold, delayed=self.delay(), rule="at_most_one_additional_coarse_step")


def packed_cost(stage, video, audio, nfe):
    from comfy.ldm.minimax.model import PackedLayout
    if len(stage.positive) != 1:
        return {"status": "scheduled_conditioning"}
    context, meta = stage.positive[0]
    layout = PackedLayout(context.shape[1], *video.shape[2:], audio.shape[-1],
                          keyframes=meta.get("minimax_keyframes"), refs=meta.get("minimax_refs"))
    lengths = {}
    for start, end, kind in layout.segments:
        lengths[kind] = lengths.get(kind, 0) + end-start
    return dict(status="reconstructed_from_stage_inputs", segments=lengths,
                rows_per_step=layout.seq_len, rows_times_nfe=layout.seq_len*nfe)
