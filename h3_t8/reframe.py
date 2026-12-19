"""Opt-in Ref2VA edit preparation: true holes, independent feather and exact ownership."""

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
from comfy.nested_tensor import NestedTensor

from .frame_grid import FPS, align_frame_count
from .core import nested_av_parts, temporal_shape
from .video_outpaint_composite import composite_masked_rgb


@dataclass(frozen=True)
class ReFramePlate:
    source: torch.Tensor
    holes: torch.Tensor
    alpha: torch.Tensor
    model_plate: torch.Tensor
    groups: tuple[tuple[int, int], ...]

    @property
    def shape(self):
        return tuple(self.source.shape)

    @property
    def frames(self):
        return int(self.source.shape[0])

    @property
    def model_frames(self):
        return int(self.model_plate.shape[0])


def _images(images, label, *, exact_shape=None, snapshot=False):
    if (not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[-1] != 3
            or min(images.shape) <= 0 or not images.is_floating_point()
            or (exact_shape is not None and images.shape != exact_shape)):
        raise ValueError(f"{label} must be a matching RGB IMAGE [frames,height,width,3]")
    # Check float64 before narrowing. Preserve the plate even if upstream reuses a CPU IMAGE.
    dtype = torch.float64 if images.dtype == torch.float64 else torch.float32
    rgb = images.detach().to(device="cpu", dtype=dtype, memory_format=torch.contiguous_format,
                             copy=snapshot and dtype == torch.float32)
    if any(not bool(torch.isfinite(x).all()) or x.min() < 0 or x.max() > 1 for x in rgb):
        raise ValueError(f"{label} must contain finite normalized RGB values")
    return rgb.float()


def _mask(mask, shape, name, *, binary=False):
    if not isinstance(mask, torch.Tensor) or tuple(mask.shape) != tuple(shape):
        raise ValueError(f"{name} requires one mask per source frame at the exact raster: {tuple(shape)}")
    if mask.is_complex():
        raise ValueError(f"{name} needs real values within 0..1")
    dtype = torch.float64 if mask.dtype == torch.float64 else torch.float32
    mask = mask.detach().to(device="cpu", dtype=dtype).contiguous()
    for plane in mask:
        if not torch.isfinite(plane).all() or plane.min() < 0 or plane.max() > 1:
            raise ValueError(f"{name} needs finite values within 0..1")
        if binary and torch.any((plane != 0) & (plane != 1)):
            raise ValueError(f"{name} is binary; explicitly threshold decoding/feathered input upstream")
    return mask.float()


def native_temporal_groups(frames):
    """Partition the T8 aligned H3 grid into 1+4+4+4+4-frame cycles."""
    aligned, tokens, _ = temporal_shape(frames)
    if frames != aligned:
        raise ValueError("temporal groups require the native 17n+5 aligned frame count")
    groups = []
    cursor = 0
    lengths = (1, 4, 4, 4, 4)
    for i in range(tokens):
        stop = cursor + lengths[i % len(lengths)]
        groups.append((cursor, stop))
        cursor = stop
    if cursor != frames:
        raise ValueError("H3 frame grid and number of video latents disagree")
    return tuple(groups)


def prepare_reframe_plate(rough_cut, hole_mask, fps, blend_alpha=None, preserve_mask=None):
    if type(fps) not in (int, float) or not math.isfinite(fps) or fps != FPS:
        raise ValueError("The ReFrame Ref2VA plate must already be 24fps; no frame or PCM retiming is performed")
    rgb = _images(rough_cut, "rough_cut", snapshot=True)
    n, h, w, _ = rgb.shape
    if w % 32 or h % 32:
        raise ValueError("Rough cut must be on H3's 32-pixel canvas grid; pad explicitly upstream")
    hole = _mask(hole_mask, (n, h, w), "true hole mask", binary=True).bool()
    if not hole.any():
        raise ValueError("No true hole pixels were supplied; an empty mask does not edit video")
    soft = torch.zeros((n, h, w), dtype=rgb.dtype) if blend_alpha is None else _mask(
        blend_alpha, (n, h, w), "blend alpha")
    protect = None if preserve_mask is None else _mask(preserve_mask, (n, h, w), "preserve mask", binary=True).bool()
    if protect is not None:
        soft = torch.where(protect, 0., soft)
    alpha = torch.where(hole, 1., soft)
    # The LoRA's grey sentinel denotes ACTUAL holes, not every selected token
    # and not the entire feather band. Overlapping protection cannot hide a hole.
    filled = torch.where(hole.unsqueeze(-1), rgb.new_tensor(128. / 255.), rgb)
    padded_count = align_frame_count(n)
    if padded_count != n:
        filled = torch.cat((filled, filled[-1:].expand(padded_count - n, h, w, 3)), dim=0)
    return ReFramePlate(rgb, hole, alpha, filled, native_temporal_groups(padded_count))


def cell_noise_mask(plate):
    redraw = (plate.alpha > 0).to(dtype=torch.float32)
    per_frame = F.max_pool2d(redraw[:, None], kernel_size=32, stride=32)[:, 0]
    if plate.model_frames > plate.frames:
        per_frame = torch.cat((per_frame, per_frame[-1:].expand(plate.model_frames - plate.frames, -1, -1)), dim=0)
    cells = torch.stack([per_frame[low:high].amax(dim=0) for low, high in plate.groups])
    return cells.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2).unsqueeze(0).unsqueeze(0)


def conditioning_inputs(plate, reference_width):
    if type(reference_width) is not int or reference_width < 32:
        raise ValueError("Reference width must be an integer of at least 32 pixels")
    _, h, w, _ = plate.model_plate.shape
    rw = min(w, reference_width)
    rh = max(32, round(h * rw / w / 2) * 2)
    image = plate.model_plate
    if (rw, rh) == (w, h):
        return image.clone()
    return F.interpolate(image.movedim(-1, 1), size=(rh, rw), mode="bilinear",
                         align_corners=False, antialias=True).movedim(1, -1)


def bind_reframe_latent(plate, reference_latent, video_vae):
    template_video, template_audio = nested_av_parts(reference_latent)
    encoded = video_vae.encode(plate.model_plate)
    if (not isinstance(encoded, torch.Tensor) or encoded.shape != template_video.shape
            or not encoded.is_floating_point() or not torch.isfinite(encoded).all()):
        raise ValueError("Rough-cut VAE latent does not match the Ref2VA AV conditioning grid")
    mask = cell_noise_mask(plate).to(device=encoded.device, dtype=encoded.dtype)
    if tuple(mask.shape) != (encoded.shape[0], 1, *encoded.shape[2:]):
        raise ValueError("ReFrame mask does not match H3 video temporal/spatial latent geometry")
    audio = template_audio.to(device=encoded.device)
    # Follow the native Ref2VA recipe's joint diffusion. Generated audio must
    # never be used as the master track; only the input PCM is handed to mux.
    return {**reference_latent, "samples": NestedTensor((encoded, audio)),
            "noise_mask": NestedTensor((mask, torch.ones_like(audio)))}


def iter_reframed_rgb(plate, decoded):
    if not isinstance(decoded, torch.Tensor):
        raise ValueError("Video VAE returned no IMAGE")
    if decoded.ndim == 5 and decoded.shape[0] == 1:
        decoded = decoded[0]
    shape = (plate.model_frames, *plate.shape[1:])
    rgb = _images(decoded, "decoded candidate", exact_shape=shape)
    for i in range(plate.frames):
        sl = slice(i, i + 1)
        yield composite_masked_rgb(plate.source[sl], rgb[sl], plate.alpha[sl])[0]


def plate_report(plate):
    _, h, w, _ = plate.shape
    coverage = cell_noise_mask(plate)
    return {
        "schema": "t8.h3.reframe.plate/v1", "native_fps": FPS, "raster": [w, h],
        "source_frames": plate.frames, "sampler_frames": plate.model_frames,
        "grey_rgb8": [128, 128, 128], "hole_pixels": int(plate.holes.sum()),
        "feather_pixels": int(((plate.alpha > 0) & ~plate.holes).sum()),
        "exact_source_owner_pixels": int((plate.alpha == 0).sum()),
        "redraw_cells": int(coverage[:, :, :, ::2, ::2].sum()),
        "token_px": 32, "time_groups": [list(x) for x in plate.groups],
        "model_mask_is_not_pixel_preservation": True,
    }
