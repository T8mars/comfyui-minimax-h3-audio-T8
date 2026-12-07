"""Per-stream weights on the difference between two predictions at the same x."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import comfy.nested_tensor
import comfy.utils
from comfy.ldm.minimax.model import FRAME_PER_TOKEN, FRAME_RESCALE
import torch
import torch.nn.functional as F


VIDEO_FPS = 24
AUDIO_LATENT_FPS = VIDEO_FPS * FRAME_RESCALE
MASK_MODES = ("static", "video_latent_frames")


@dataclass(frozen=True, slots=True)
class PromptEditScope:
    video_strength: float = 1.0
    audio_strength: float = 0.0
    video_start: float = 0.0
    video_end: float = 0.0
    audio_start: float = 0.0
    audio_end: float = 0.0
    mask_mode: str = "static"
    video_mask: torch.Tensor | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        for name in (
            "video_strength",
            "audio_strength",
            "video_start",
            "video_end",
            "audio_start",
            "audio_end",
        ):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        for start, end in (
            (self.video_start, self.video_end),
            (self.audio_start, self.audio_end),
        ):
            if start < 0 or end < 0 or (end != 0 and end <= start):
                raise ValueError(
                    "Use a nonnegative start and an end greater than start, or end=0 for clip end"
                )
        if self.mask_mode not in MASK_MODES:
            raise ValueError("Unknown video mask mode")
        mask = self.video_mask
        if mask is None:
            return
        if (
            not isinstance(mask, torch.Tensor)
            or mask.ndim not in (2, 3)
            or not mask.numel()
        ):
            raise ValueError(
                "Use a ComfyUI MASK [B,H,W] or [T,H,W] for prompt-edit scope"
            )
        mask = mask.detach().to(device="cpu", dtype=torch.float32).clone()
        if not torch.isfinite(mask).all() or torch.any((mask < 0) | (mask > 1)):
            raise ValueError("The prompt-edit mask must be finite and in [0,1]")
        object.__setattr__(self, "video_mask", mask)

    def settings(self):
        return {
            "video_strength": self.video_strength,
            "audio_strength": self.audio_strength,
            "video_seconds": [self.video_start, self.video_end or None],
            "audio_seconds": [self.audio_start, self.audio_end or None],
            "video_mask_shape": list(self.video_mask.shape)
            if self.video_mask is not None
            else None,
            "mask_mode": self.mask_mode,
            "time_policy": "token centers in [start, end); seconds from clip start",
            "scope": "same-input prediction delta only; does not freeze decoded pixels or audio",
        }


def _kind(shape):
    if not shape or min(shape) <= 0:
        raise ValueError("Empty tensor cannot define a prompt-edit stream")
    if len(shape) == 5:
        return "video"
    if len(shape) == 4 and shape[2] == 2:
        return "audio"
    raise ValueError(
        f"Cannot identify H3 stream {tuple(shape)}: expected B,C,T,H,W or B,C,2,T"
    )


def stream_shapes(value):
    parts = value.unbind() if getattr(value, "is_nested", False) else (value,)
    shapes = tuple(tuple(part.shape) for part in parts)
    _validate_shapes(shapes)
    return shapes


def _validate_shapes(shapes):
    streams = tuple(_kind(shape) for shape in shapes)
    if streams not in (("video",), ("audio",), ("video", "audio")):
        raise ValueError(
            "H3 prompt-edit expects a video stream, an audio stream, or ordered video/audio"
        )
    if len(shapes) == 2 and shapes[0][0] != shapes[1][0]:
        raise ValueError("H3 video and audio batch counts do not match")
    return streams


def _window(kind, count, start, end):
    if start == 0 and end == 0:
        return torch.ones(count, dtype=torch.bool)
    if kind == "video":
        widths = torch.tensor(
            [FRAME_PER_TOKEN[i % len(FRAME_PER_TOKEN)] for i in range(count)],
            dtype=torch.float64,
        )
        centers = (widths.cumsum(0) - widths * 0.5) / VIDEO_FPS
    else:
        centers = (torch.arange(count, dtype=torch.float64) + 0.5) / AUDIO_LATENT_FPS
    return (centers >= start) & ((centers < end) if end else True)


def _video_mask(scope, shape):
    batch, _, tokens, height, width = shape
    mask = scope.video_mask
    if mask is None:
        return None
    mask = mask.unsqueeze(0) if mask.ndim == 2 else mask
    if scope.mask_mode == "static":
        if mask.shape[0] not in (1, batch):
            raise ValueError(
                "Static prompt-edit MASK needs one image or one per video batch"
            )
    elif mask.shape[0] != tokens:
        raise ValueError(
            f"Per-token prompt-edit MASK needs exactly {tokens} video latent frames"
        )
    if mask.shape[-2:] != (height, width):
        mask = F.interpolate(mask[:, None], size=(height, width), mode="nearest-exact")[
            :, 0
        ]
    return mask[:, None, None] if scope.mask_mode == "static" else mask[None, None]


def _stream_weights(scope, kind, shape, sample):
    strength = getattr(scope, kind + "_strength")
    count = shape[2] if kind == "video" else shape[-1]
    time = _window(
        kind, count, getattr(scope, kind + "_start"), getattr(scope, kind + "_end")
    )
    grid = (1, 1, count, 1, 1) if kind == "video" else (1, 1, 1, count)
    weights = time.to(torch.float32).reshape(grid)
    if kind == "video":
        mask = _video_mask(scope, shape)
        if mask is not None:
            weights = weights * mask
    weights = weights * strength
    mask_min, mask_max = float(weights.min()), float(weights.max())
    scalar = mask_min if mask_min == mask_max else None
    # Keep weights small (broadcasted, no per-channel replication) while two
    # model passes are executing. Mixed-magnitude arithmetic uses at least fp32.
    dtype = torch.float64 if sample.dtype == torch.float64 else torch.float32
    return (scalar if scalar is not None else weights.to(sample.device, dtype=dtype)), {
        "shape": list(shape),
        "time_tokens_selected": int(time.sum()),
        "time_tokens_total": count,
        "nonzero_weight": bool(torch.any(weights != 0)),
        "weight_range": [mask_min, mask_max],
    }


class PreparedPromptEdit:
    def __init__(self, scope, sample, declared_shapes=None):
        if not isinstance(scope, PromptEditScope):
            raise TypeError("Connect an H3 Prompt Edit Scope")
        self.layout = "nested" if getattr(sample, "is_nested", False) else "single"
        if self.layout == "nested":
            parts = sample.unbind()
            self.shapes = stream_shapes(sample)
        elif sample.ndim == 3:
            if declared_shapes is None:
                raise ValueError(
                    "Packed prompt edit needs the actual AV stream shapes from the sampler"
                )
            self.layout = "packed"
            self.shapes = tuple(tuple(s) for s in declared_shapes)
            _validate_shapes(self.shapes)
            if len(self.shapes) != 2 or tuple(sample.shape) != self._packed_shape():
                raise ValueError(
                    "Packed sampler input does not match the declared video/audio sizes"
                )
            parts = comfy.utils.unpack_latents(sample, self.shapes)
        else:
            parts = (sample,)
            self.shapes = stream_shapes(sample)
        if (
            declared_shapes is not None
            and tuple(tuple(s) for s in declared_shapes) != self.shapes
        ):
            raise ValueError("Sampler and actual prompt-edit stream shapes disagree")
        self.weights = []
        self.report = {"layout": self.layout, "streams": {}}
        for kind, part in zip(_validate_shapes(self.shapes), parts, strict=True):
            w, info = _stream_weights(scope, kind, tuple(part.shape), part)
            self.weights.append(w)
            self.report["streams"][kind] = info

    def _packed_shape(self):
        return (self.shapes[0][0], 1, sum(math.prod(s[1:]) for s in self.shapes))

    @property
    def branch(self):
        if all(isinstance(w, float) and w == 0.0 for w in self.weights):
            return "original"
        if all(isinstance(w, float) and w == 1.0 for w in self.weights):
            return "edited"
        return "both"

    def _parts(self, value):
        nested = getattr(value, "is_nested", False)
        if self.layout == "nested" and nested:
            parts = value.unbind()
        elif (
            self.layout == "packed"
            and not nested
            and tuple(value.shape) == self._packed_shape()
        ):
            parts = comfy.utils.unpack_latents(value, self.shapes)
        elif self.layout == "single" and not nested:
            parts = (value,)
        else:
            raise ValueError(
                "Prompt-edit prediction layout differs from its sampler input"
            )
        if tuple(tuple(p.shape) for p in parts) != self.shapes:
            raise ValueError(
                "Prompt-edit prediction shape differs from its sampler input"
            )
        return parts

    def blend(self, original, edited):
        values = []
        for a, b, w in zip(
            self._parts(original), self._parts(edited), self.weights, strict=True
        ):
            if isinstance(w, float) and w in (0.0, 1.0):
                values.append(a if w == 0.0 else b)
                continue
            dtype = torch.float64 if a.dtype == torch.float64 else torch.float32
            av, bv = a.to(dtype), b.to(dtype)
            if isinstance(w, torch.Tensor):
                w = w.to(device=a.device, dtype=dtype)
            mixed = (av + w * (bv - av)).to(a.dtype)
            if isinstance(w, torch.Tensor):
                # Do not let 0 * a nonfinite difference replace a passthrough value.
                mixed = torch.where(w == 0, a, torch.where(w == 1, b, mixed))
            values.append(mixed)
        if self.layout == "nested":
            return comfy.nested_tensor.NestedTensor(values)
        if self.layout == "packed":
            return comfy.utils.pack_latents(values)[0]
        return values[0]
