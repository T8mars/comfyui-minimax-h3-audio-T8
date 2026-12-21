"""Opt-in dense reference reduction for the existing H3 SPEED stage loop."""
from __future__ import annotations

from dataclasses import replace
import math

import torch

from .core import empty_av_latent, nested_av_parts


@torch.no_grad()
def shrink_spatial(x, height, width, *, chunk=64):
    """Keep low DCT modes and correct the DC normalization of orthogonal bases."""
    from .speed_advanced import _dct_basis_cpu

    if x.ndim != 5 or not x.is_floating_point() or not x.numel():
        raise ValueError("Expected nonempty video latent [B,C,T,H,W]")
    h, w = x.shape[-2:]
    if not (0 < height <= h and 0 < width <= w and chunk > 0):
        raise ValueError("Invalid reduced grid or chunk size")
    if (h, w) == (height, width):
        return x

    def transform(src, dst):
        # Project once per axis, instead of materialising two spectra per frame.
        old = _dct_basis_cpu(src)[:dst].double()
        new = _dct_basis_cpu(dst).double()
        return ((new.T @ old) * math.sqrt(dst / src)).to(x.device, torch.float32)

    left, right = transform(h, height), transform(w, width).T
    flat = x.reshape(-1, h, w)
    output = x.new_empty((len(flat), height, width))
    for pos in range(0, len(flat), chunk):
        batch = flat[pos:pos + chunk].float()
        output[pos:pos + chunk].copy_(left @ batch @ right)
    return output.reshape(*x.shape[:-2], height, width)


def _rows(layout):
    return sum(end - start for start, end, kind in layout.segments if kind == 'ref_img')


def reduce_dense(positive, video, audio, *, scale, chunk=64):
    """Rebuild packed positions from fresh descriptors; never reuse an old layout."""
    from comfy.ldm.minimax.model import PackedLayout

    if not math.isfinite(scale) or not 0 < scale <= 1:
        raise ValueError("Scale must be in (0,1]")
    if scale == 1:
        return positive, {"reason": "full_grid"}
    if len(positive) != 1:
        return positive, {"reason": "scheduled_conditioning"}
    context, meta = positive[0]
    refs = meta.get('minimax_refs')
    if not refs:
        return positive, {"reason": "no_references"}
    if meta.get("minimax_keyframes") or "layout" in meta or "t8_visual_marker_binding" in meta:
        return positive, {"reason": "requires_native_conditioning"}
    for ref in refs:
        if ref.get('kind') not in ('video', 'image', 'video_audio', 'audio'):
            return positive, {"reason": "unrecognized_reference"}
        if ref.get('is_sparse') or any(k in ref for k in ("indices", "position_ids", "mask")):
            return positive, {"reason": "sparse_or_masked"}
        if ref["kind"] == "audio":
            continue
        value = ref.get('latent')
        if (not isinstance(value, torch.Tensor) or value.ndim != 5 or
                tuple(value.shape[2:]) != (ref.get("latent_t", 1), ref["latent_h"], ref["latent_w"])
                or value.shape[-1] % 2 or value.shape[-2] % 2):
            return positive, {"reason": "nonstandard_geometry"}

    def layout(items):
        return PackedLayout(context.shape[1], *video.shape[2:], audio.shape[-1], refs=items)

    original = layout(refs)
    count = _rows(original)
    info = dict(before=count, total=original.seq_len, after=count)
    if not count or count * 10 < original.seq_len:
        return positive, dict(info, reason="below_ten_percent")

    reduced = []
    for ref in refs:
        if ref["kind"] == "audio":
            reduced.append(ref)
            continue
        h, w = (max(2, 2 * round(ref[key] * scale / 2)) for key in ('latent_h', 'latent_w'))
        reduced.append(dict(ref, latent_h=h, latent_w=w, latent=shrink_spatial(ref["latent"], h, w, chunk=chunk)))
    after = layout(reduced)
    info["after"] = _rows(after)
    if info["after"] == count:
        return positive, dict(info, reason="grid_rounding")
    if original.seq_len - count != after.seq_len - info["after"]:
        raise ValueError("Reference scaling changed non-reference row count")
    return [[context, dict(meta, minimax_refs=reduced)]], dict(info, reason="reduced")


class StageReferences:
    """Use the complete grid as the only source, including for three or more stages."""
    def __init__(self, source, final, chunk, build):
        self.source = source
        self.final = (final['width'], final['height'])
        self.chunk = chunk
        self.build = build
        self.full = None
        self.records = []

    def stage(self, width, height):
        # Only full visual references, no keyframe or per-pixel masks: preserve
        # native rebuilding for time-dependent controls and audio locks.
        if (self.source.get('audio_mode') != 'native'
                or any(self.source.get(k) is not None for k in ('first_frame', 'last_frame', 'drive_audio'))
                or not (self.source.get('ref_images') or self.source.get('ref_videos'))):
            self.records.append({"reason": "native_stage_rebuild"})
            return self.build(self.source, width, height)
        if self.full is None:
            self.full = self.build(self.source, *self.final)
        if self.final == (width, height):
            self.records.append({"reason": "full_grid"})
            return self.full
        target, _ = empty_av_latent(width, height, self.source["length"])
        video, audio = nested_av_parts(target)
        _, full_audio = nested_av_parts(self.full.latent)
        if "noise_mask" in self.full.latent or full_audio.shape != audio.shape:
            self.records.append({"reason": "native_audio_rebuild"})
            return self.build(self.source, width, height)
        scale = min(width / self.final[0], height / self.final[1])
        positive, info = reduce_dense(self.full.positive, video, audio, scale=scale, chunk=self.chunk)
        self.records.append(info)
        if info['reason'] != "reduced":
            return self.build(self.source, width, height)
        return replace(self.full, positive=positive, latent=target, route="dense_ref_dct",
                       report=self.full.report + f"\nSPEED reduced canvas={width}x{height}, "
                       f"ref rows={info['before']}->{info['after']}")
