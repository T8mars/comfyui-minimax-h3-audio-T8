"""Source-clocked, opt-in performance transfer. No tracking or model loaded here."""

from dataclasses import dataclass
from fractions import Fraction
import json

import torch

from .frame_grid import FPS, align_frame_count
from .reframe import _images, _mask
from .video_outpaint_composite import composite_masked_rgb


MODES = ("replace_performer", "replace_setting")
GUIDES = ("pose", "foreground_depth")


@dataclass(frozen=True, eq=False)
class PerformancePlan:
    source: torch.Tensor
    motion: torch.Tensor
    target: torch.Tensor
    actor: torch.Tensor | None
    alpha: torch.Tensor | None
    edges: tuple[int, ...]
    source_audio: dict | None
    mode: str
    guide_kind: str


@dataclass(frozen=True, eq=False)
class PerformanceShot:
    plan: PerformancePlan
    ordinal: int
    start: int
    stop: int
    model_frames: int


@dataclass(frozen=True, eq=False)
class PerformanceTake:
    shot: PerformanceShot
    frames: torch.Tensor


def _edges(raw, extent):
    try:
        cuts = json.loads(raw)
    except (TypeError, ValueError) as err:
        raise ValueError("Hard cuts must be a JSON array of zero-based source frame indices") from err
    if (type(cuts) is not list or any(type(x) is not int or not 0 < x < extent for x in cuts)
            or cuts != sorted(set(cuts))):
        raise ValueError("Hard cuts must be unique, strictly increasing, and inside the source")
    return 0, *cuts, extent


def _validate_pcm(source_audio, frames):
    if source_audio is None:
        return
    if not isinstance(source_audio, dict):
        raise ValueError("Original track needs an AUDIO object")
    pcm, rate = source_audio.get("waveform"), source_audio.get("sample_rate")
    if (type(rate) is not int or rate <= 0 or not isinstance(pcm, torch.Tensor) or pcm.dtype != torch.float32
            or pcm.ndim != 3 or pcm.shape[0] != 1 or pcm.shape[1] < 1
            or pcm.shape[-1] != round(Fraction(frames * rate, FPS)) or not torch.isfinite(pcm).all()):
        raise ValueError("Original track must be finite float32 PCM on the full source timeline; conform it explicitly first")


def prepare_performance(source, motion, target, cuts_json, mode, guide_kind, fps=24, *, actor=None,
                        replace_alpha=None, protect=None, source_audio=None):
    if mode not in MODES or guide_kind not in GUIDES:
        raise ValueError("Select an explicit performance objective and motion guide type")
    if type(fps) not in (int, float) or fps != FPS:
        raise ValueError("Source and controls must already use the native 24-fps clock")
    source = _images(source, "source")
    count, height, width, _ = source.shape
    if height % 32 or width % 32:
        raise ValueError("Source must already use the H3 32-pixel grid")
    motion = _images(motion, "foreground motion guide", exact_shape=source.shape)
    if torch.equal(motion, source):
        raise ValueError("Motion guide must not be an unchanged copy of the source RGB video")
    target = _images(target, "target reference")
    if len(target) != 1:
        raise ValueError("Use exactly one person reference for Replace or one setting reference for Rescene")
    if actor is not None:
        if mode != "replace_setting":
            raise ValueError("A separate source actor picture is only used with Replace Setting")
        actor = _images(actor, "isolated actor reference")
        if len(actor) != 1:
            raise ValueError("Use exactly one isolated actor reference")
    alpha = None
    if mode == "replace_performer":
        alpha = _mask(replace_alpha, source.shape[:-1], "performer replacement alpha")
        if protect is not None:
            protected = _mask(protect, source.shape[:-1], "foreground occluder / companion protection", binary=True)
            alpha = torch.where(protected.bool(), 0.0, alpha)
        if not torch.any(alpha > 0):
            raise ValueError("No editable subject pixels remain after protection")
    elif replace_alpha is not None or protect is not None:
        raise ValueError("Replace Setting does not preserve source-scene pixels or use replacement masks")
    _validate_pcm(source_audio, count)
    return PerformancePlan(source, motion, target, actor, alpha, _edges(cuts_json, count), source_audio,
                           mode, guide_kind)


def performance_shot(plan, index):
    if not isinstance(plan, PerformancePlan) or type(index) is not int or not 0 <= index < len(plan.edges) - 1:
        raise ValueError("Choose an existing zero-based shot; a cut index is the first frame of the next shot")
    start, stop = plan.edges[index:index+2]
    return PerformanceShot(plan, index, start, stop, align_frame_count(stop - start))


def _pad_last(frames, count):
    missing = count - len(frames)
    return torch.cat((frames, frames[-1:].expand(missing, -1, -1, -1)), dim=0) if missing else frames


def shot_reference_inputs(shot):
    """Only Replace sees source scenery; Rescene gets target pictures + abstract motion."""
    plan, span = shot.plan, slice(shot.start, shot.stop)
    pictures = {"ref_image_0": plan.target}
    motion = _pad_last(plan.motion[span], shot.model_frames)
    if plan.mode == "replace_performer":
        # Do not show the original performer in Video 1. Pixels at a soft
        # output boundary are hidden in the reference too, not just alpha=1.
        source = torch.where(plan.alpha[span, ..., None] > 0, 0.5, plan.source[span])
        return pictures, {"ref_video_0": _pad_last(source, shot.model_frames), "ref_video_1": motion}
    if plan.actor is not None:
        pictures["ref_image_1"] = plan.actor
    return pictures, {"ref_video_0": motion}


def shot_dialogue(shot, dialogue):
    """Dialogue guide is a separate full-timeline input, not the deliverable soundtrack."""
    if dialogue is None:
        return None
    _validate_pcm(dialogue, len(shot.plan.source))
    rate = dialogue["sample_rate"]
    start = round(Fraction(shot.start * rate, FPS))
    stop = round(Fraction(shot.stop * rate, FPS))
    return {**dialogue, "waveform": dialogue["waveform"][..., start:stop]}


def finish_performance_shot(shot, decoded):
    plan = shot.plan
    # Core's SD VAE returns BTHWC for video. IMAGE-only providers can
    # already return THWC. Unwrap precisely one native batch, never merge
    # batches or infer a shortened timeline from the decoded result.
    expected = (shot.model_frames, *plan.source.shape[1:])
    actual = tuple(decoded.shape) if isinstance(decoded, torch.Tensor) else None
    if actual == (1, *expected):
        decoded = decoded[0]
    elif actual != expected:
        raise ValueError(f"decoded shot must be a matching RGB IMAGE: expected {expected} or {(1, *expected)}, got {actual}")
    decoded = _images(decoded, "decoded shot", exact_shape=expected)[:shot.stop-shot.start]
    if plan.mode == "replace_performer":
        span = slice(shot.start, shot.stop)
        decoded = composite_masked_rgb(plan.source[span], decoded, plan.alpha[span])
    return PerformanceTake(shot, decoded)


def assemble_performance(plan, takes):
    if (not isinstance(plan, PerformancePlan) or len(takes) != len(plan.edges) - 1
            or any(not isinstance(take, PerformanceTake) or take.shot.plan is not plan or take.shot.ordinal != i
                   for i, take in enumerate(takes))):
        raise ValueError("Connect one take from this same plan per cut, in exact source order; no missing/repeated shots")
    frames = torch.cat([take.frames for take in takes], dim=0)
    if frames.shape != plan.source.shape:
        raise ValueError("Assembled takes changed the source geometry or frame count")
    report = dict(schema="t8.h3.performance-transfer/v1", mode=plan.mode, guide=plan.guide_kind,
                  native_raster=[int(frames.shape[2]), int(frames.shape[1])], native_frames=len(frames), fps=FPS,
                  cuts=list(plan.edges[1:-1]), model_slots=[take.shot.model_frames for take in takes],
                  original_audio_passthrough=plan.source_audio is not None, generated_audio_used=False,
                  source_rgb_background_retained=plan.alpha is not None,
                  reviewed_pose_lip_or_identity=False)
    return frames, plan.source_audio, report
