"""Two cast lanes, with separate silhouette, frame-clocked audio, and beat text."""

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
from math import pi
import re

import torch

from .frame_grid import FPS
from .reframe import _images, _mask
from .trajectory_control_advanced import _paste_reference, validate_trajectory_control_plan


CUE_RATE = 48000
CUE_TONES = {"tap": 480, "chime": 1120}
ROLE_ID = re.compile(r"[A-Za-z0-9_.-]{1,48}")
COLORS = ((.96, .25, .14), (.12, .81, .76))


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _tensor_hash(value):
    array = value.detach().cpu().contiguous().numpy()
    h = sha256(canonical(list(array.shape)).encode("utf-8"))
    h.update(memoryview(array).cast("B"))
    return h.hexdigest()


@dataclass(frozen=True, eq=False)
class BlockingPlan:
    trajectory_json: str
    ids: tuple[str, str]
    pictures: tuple[torch.Tensor, torch.Tensor]
    mattes: tuple[torch.Tensor, torch.Tensor]
    beat_json: str
    manifest_json: str
    plan_sha256: str


@dataclass(frozen=True, eq=False)
class BlockingBinding:
    plan: BlockingPlan
    visual: bool
    audio: bool
    beats: bool
    cue_hash: str | None
    condition_sha256: str


def _parse_beats(raw, ids, length):
    try:
        items = json.loads(raw)
    except (ValueError, TypeError) as e:
        raise ValueError("Beats must be a JSON array of per-target frame events") from e
    if type(items) is not list:
        raise ValueError("Beats must be a JSON array of per-target frame events")
    output = []
    unique = set()
    for item in items:
        if type(item) is not dict or not {"target", "frame"} <= item.keys() or item.keys() - {
                "target", "frame", "text", "cue", "duration_frames"}:
            raise ValueError("Beat keys are target, frame, text, cue, and duration_frames")
        role = item["target"]
        frame = item["frame"]
        text = item.get("text", "")
        cue = item.get("cue", "off")
        duration = item.get("duration_frames", 1)
        if (not isinstance(role, str) or role not in ids or type(frame) is not int or not 0 <= frame < length
                or not isinstance(text, str) or not isinstance(cue, str) or cue not in (*CUE_TONES, "off")
                or type(duration) is not int or duration < 1 or frame + duration > length):
            raise ValueError("Each beat needs a known target, an in-range integer frame/duration, and off/tap/chime")
        # One authored action at any frame for a given target. The other target
        # may have a simultaneous action and its own independent cue channel.
        key = (role, frame)
        if key in unique:
            raise ValueError("Duplicate event for the same target and frame")
        unique.add(key)
        cleaned = " ".join(text.split())
        if not cleaned and cue == "off":
            raise ValueError("Each beat requires action text or an audio cue")
        output.append(dict(target=role, frame=frame, text=cleaned, cue=cue, duration_frames=duration))
    output.sort(key=lambda item: (item["frame"], ids.index(item["target"])))
    last_end = dict.fromkeys(ids, 0)
    for item in output:
        if item["cue"] == "off":
            continue
        if item["frame"] < last_end[item["target"]]:
            raise ValueError("Audio cues may overlap between targets, not within one target channel")
        last_end[item["target"]] = item["frame"] + item["duration_frames"]
    return output


def _track_contract(plan, ids):
    p = validate_trajectory_control_plan(plan)
    if p["fps"] != FPS or type(p["length"]) is not int or p["length"] < 5 or (p["length"] - 5) % 17:
        raise ValueError("Blocking needs a trajectory on native 24 fps and 17n+5 frames")
    if any(type(p[k]) is not int or p[k] <= 0 or p[k] % 32 for k in ("width", "height")):
        raise ValueError("Blocking needs a native 32-pixel H3 canvas")
    track_ids = [track["object_id"] for track in p["tracks"]]
    if len(track_ids) != 2 or set(track_ids) != set(ids):
        raise ValueError("Connect one explicit trajectory for each of the two target IDs")
    if any(len(track["frames"]) != p["length"] for track in p["tracks"]):
        raise ValueError("Each target trajectory must cover the full native timeline")
    return p


def _manifest(trajectory, ids, pictures, mattes, beats):
    return dict(schema="t8.h3.blocking-cues/v1", trajectory_sha256=trajectory["plan_sha256"],
                raster=[trajectory["width"], trajectory["height"]], length=trajectory["length"], fps=FPS,
                role_order=list(ids), picture_shas=[_tensor_hash(x) for x in pictures],
                matte_shas=[_tensor_hash(x) for x in mattes], ordered_beats=beats)


def prepare_blocking(trajectory_plan, target_a_id, target_b_id, target_a_image, target_b_image,
                     target_a_matte, target_b_matte, beats_json):
    ids = (target_a_id, target_b_id)
    if any(not isinstance(v, str) or ROLE_ID.fullmatch(v) is None for v in ids) or ids[0] == ids[1]:
        raise ValueError("Choose two different explicit target IDs using letters, digits, dot, underscore, or hyphen")
    trajectory = _track_contract(trajectory_plan, ids)
    pictures, mattes = [], []
    for role, picture, matte in zip(ids, (target_a_image, target_b_image), (target_a_matte, target_b_matte)):
        picture = _images(picture, f"{role} reference")
        if len(picture) != 1:
            raise ValueError("Each role uses its own single identity image, never an image batch or shared placeholder")
        alpha = _mask(matte, picture.shape[:-1], f"{role} foreground matte")
        if not torch.any(alpha > 0) or not torch.any(alpha < 1):
            raise ValueError(f"{role} supplied no usable silhouette: include visible foreground and transparent background")
        # Explicit matte owns the image conditioning. Neutralize image backgrounds
        # without changing the target RGB where alpha is 1.
        alpha = alpha.clone()
        isolated = torch.lerp(torch.full_like(picture, .20), picture, alpha.unsqueeze(-1))
        pictures.append(isolated.contiguous())
        mattes.append(alpha)
    beats = _parse_beats(beats_json, ids, trajectory["length"])
    text = canonical(_manifest(trajectory, ids, pictures, mattes, beats))
    return BlockingPlan(canonical(trajectory), ids, tuple(pictures), tuple(mattes), canonical(beats), text,
                        sha256(text.encode("utf-8")).hexdigest())


def verify_blocking(plan):
    if not isinstance(plan, BlockingPlan):
        raise ValueError("Connect a prepared T8 blocking/cue plan")
    trajectory = _track_contract(json.loads(plan.trajectory_json), plan.ids)
    beats = json.loads(plan.beat_json)
    text = canonical(_manifest(trajectory, plan.ids, plan.pictures, plan.mattes, beats))
    if text != plan.manifest_json or sha256(text.encode("utf-8")).hexdigest() != plan.plan_sha256:
        raise ValueError("Blocking plan content changed after binding")
    return trajectory, beats


def render_silhouettes(plan, trajectory):
    n, h, w = (trajectory[key] for key in ("length", "height", "width"))
    guide = torch.full((n, h, w, 3), .12, dtype=torch.float32)
    union = torch.zeros((n, h, w), dtype=torch.float32)
    tracks = {t["object_id"]: t["frames"] for t in trajectory["tracks"]}
    for i, role in enumerate(plan.ids):
        picture = plan.pictures[i][0]
        sprite = picture.new_tensor(COLORS[i]).view(1, 1, 3).expand_as(picture)
        for j, bounds in enumerate(tracks[role]):
            _paste_reference(guide[j], union[j], sprite, plan.mattes[i][0], bounds, bounds["strength"])
    return guide


def render_audio_cues(ids, beats, frames):
    """Exact audible onset at frame * 2000; A is left and B is right."""
    size = CUE_RATE // FPS
    pcm = torch.zeros((1, 2, frames * size), dtype=torch.float32)
    placement = []
    for event in beats:
        tone = event["cue"]
        if tone == "off":
            continue
        index = ids.index(event["target"])
        first, count = event["frame"] * size, event["duration_frames"] * size
        xs = torch.arange(count, dtype=torch.float64)
        decay = (1 - xs / count).square()
        pulse = (.16 * (2 * pi * CUE_TONES[tone] * xs / CUE_RATE).cos() * decay).to(torch.float32)
        pcm[0, index, first:first + count] = pulse
        placement.append(dict(target=event["target"], frame=event["frame"], channel=index,
                              cue=tone, start_sample=first, stop_sample=first + count))
    return {"sample_rate": CUE_RATE, "waveform": pcm}, placement


def conditioning_parts(plan, base_prompt, use_visual, use_audio, use_beats):
    """Obtain real inputs for the native encoders, never a precomposed master mix."""
    trajectory, beats = verify_blocking(plan)
    if not isinstance(base_prompt, str) or not base_prompt.strip():
        raise ValueError("Supply a nonempty shot prompt")
    if any(type(x) is not bool for x in (use_visual, use_audio, use_beats)):
        raise ValueError("Each condition lane needs its own on/off switch")
    if use_audio and not any(e["cue"] != "off" for e in beats):
        raise ValueError("Audio cue is on but the timeline has no non-silent cue")
    if use_beats and not any(e["text"] for e in beats):
        raise ValueError("Beat prompt is on but the timeline has no action text")
    length = trajectory["length"]
    role_refs = dict(zip(("ref_image_0", "ref_image_1"), plan.pictures))
    lines = [base_prompt, f"Cast: {plan.ids[0]} is <Picture 1>. {plan.ids[1]} is <Picture 2>.",
             f"If brief audio timing marks are provided, left is for {plan.ids[0]} and right is for {plan.ids[1]}."]
    visual = None
    if use_visual:
        visual = {"ref_video_0": render_silhouettes(plan, trajectory)}
        lines.append(f"Follow the positions in <Video 1>: warm red is {plan.ids[0]}, teal is {plan.ids[1]}.")
    audio, placement = None, []
    if use_audio:
        audio, placement = render_audio_cues(plan.ids, beats, length)
    if use_beats:
        for event in beats:
            if event["text"]:
                seconds = float(Fraction(event["frame"], FPS))
                lines.append(f"<{seconds:.3f} seconds> {event['target']} ({'Picture 1' if event['target']==plan.ids[0] else 'Picture 2'}): {event['text']}")
    receipt = dict(plan_sha256=plan.plan_sha256, native_frames=length, fps=FPS,
                   raster=[trajectory["width"], trajectory["height"]], roles=list(plan.ids),
                   enabled=dict(visual=use_visual, audio=use_audio, per_target_beats=use_beats),
                   cue_sample_rate=CUE_RATE if use_audio else None, cue_events=placement,
                   beat_events=[e for e in beats if e["text"]] if use_beats else [],
                   synthesis_quality_verified=False)
    prompt = "\n".join(lines)
    cue_hash = _tensor_hash(audio["waveform"]) if audio is not None else None
    condition_id = sha256(canonical([plan.plan_sha256, use_visual, use_audio, use_beats, cue_hash, prompt]).encode("utf-8")).hexdigest()
    binding = BlockingBinding(plan, use_visual, use_audio, use_beats, cue_hash, condition_id)
    return role_refs, visual, audio, prompt, binding, {**receipt, "condition_sha256": condition_id}


def final_audio_for_blocking(binding, original_audio):
    """Check provenance and duration; no guide/decoded audio participates in export."""
    from .performance_transfer import _validate_pcm

    if not isinstance(binding, BlockingBinding):
        raise ValueError("Connect the conditioning binding from the same blocking render")
    trajectory, beats = verify_blocking(binding.plan)
    _validate_pcm(original_audio, trajectory["length"])
    if original_audio is not None and original_audio["sample_rate"] == CUE_RATE and any(e["cue"] != "off" for e in beats):
        cue, _ = render_audio_cues(binding.plan.ids, beats, trajectory["length"])
        if _tensor_hash(original_audio["waveform"]) == _tensor_hash(cue["waveform"]):
            raise ValueError("This is the synthetic guide cue, not an original soundtrack")
    return original_audio, trajectory
