"""Opt-in, render-only delivery from already accepted H3 windows."""

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import uuid

import numpy as np

from . import long_video_delivery as delivery


SCHEMA = "t8.long_video.redelivery.v1"
_IDENTITY_FIELDS = (
    "index", "candidate_id", "video_sha256", "frame_count", "width", "height",
    "fps", "sample_rate", "timeline_start_frame", "timeline_end_frame",
    "audio_start_sample", "audio_end_sample",
)


def _digest(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")).hexdigest()


def _receipt(path, body):
    delivery._atomic_write_json(path, {"body": body, "sha256": _digest(body)})


def _read_receipt(path):
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (isinstance(payload, dict) and set(payload) == {"body", "sha256"}
                and isinstance(payload["body"], dict)
                and _digest(payload["body"]) == payload["sha256"]):
            return payload["body"]
    except (FileNotFoundError, UnicodeError, ValueError):
        pass
    return None


def _matches(path, digest, size=None):
    try:
        return (path.is_file() and (size is None or path.stat().st_size == size)
                and delivery._sha256_file(path) == digest)
    except FileNotFoundError:
        return False


def _fsync(path):
    with path.open("rb+") as handle:
        os.fsync(handle.fileno())


def _inside(root, *parts):
    return delivery._resolve_inside(root, root.joinpath(*parts))


def _token(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[A-Za-z0-9_-]{1,128}", value))


@dataclass(frozen=True)
class _Window:
    segment: dict
    key: str
    location: Path

    @property
    def samples(self):
        return self.segment["audio_end_sample"] - self.segment["audio_start_sample"]

    def files(self, attempt):
        return (_inside(self.location, attempt, "video.mp4"),
                _inside(self.location, attempt, "audio.f32"))

    def committed(self):
        body = _read_receipt(_inside(self.location, "receipt.json"))
        if (not body or body.get("window_sha256") != self.key
                or body.get("audio_samples") != self.samples
                or not _token(body.get("attempt"))):
            return None
        video, pcm = self.files(body["attempt"])
        if (_matches(video, body.get("video_sha256"))
                and _matches(pcm, body.get("pcm_sha256"), self.samples * 8)):
            return video, pcm, body
        return None


class _Delivery:
    def __init__(self, chain_id, filename_prefix, require_final_segment,
                 audio_seam_policy, bridge_ms, crf):
        if audio_seam_policy not in {"none", "cosine_bridge"}:
            raise ValueError("audio_seam_policy must be none or cosine_bridge")
        if (isinstance(bridge_ms, bool) or not isinstance(bridge_ms, (int, float))
                or not math.isfinite(bridge_ms) or not 0 <= bridge_ms <= 50):
            raise ValueError("bridge_ms must be between 0 and 50")
        if type(crf) is not int or not 0 <= crf <= 51:
            raise ValueError("crf must be an integer from 0 to 51")
        if type(require_final_segment) is not bool:
            raise ValueError("require_final_segment must be a boolean")
        self.chain_id = chain_id
        self.root = delivery.long_video_chain_root(chain_id)
        self.cache = _inside(self.root, "redelivery")
        self.assembled = _inside(self.root, "assembled")
        # Do not silently deliver a stale backup after a damaged primary.
        for name in (delivery.MANIFEST_NAME, delivery.MANIFEST_BACKUP_NAME):
            _inside(self.root, name)
        self.manifest, source = delivery.load_delivery_manifest(chain_id, allow_new=True)
        if source == "backup":
            raise ValueError("Recover the primary long-video manifest before render-only delivery")
        self.prefix = delivery._safe_token(filename_prefix or "H3_Long_Video",
                                           fallback_prefix="H3_Long_Video")
        self.require_final = require_final_segment
        self.settings = dict(crf=crf, audio_seam_policy=audio_seam_policy,
                             bridge_ms=float(bridge_ms) if audio_seam_policy != "none" else 0.0)
        self.manifest_key = _digest(self.manifest)
        self.windows = []
        parent = None
        first = self.manifest["segments"][0] if self.manifest["segments"] else None
        for segment in self.manifest["segments"]:
            identity = {name: segment[name] for name in _IDENTITY_FIELDS}
            if (not _token(identity["candidate_id"])
                    or not isinstance(identity["video_sha256"], str)
                    or not re.fullmatch(r"[a-f0-9]{64}", identity["video_sha256"])):
                raise ValueError("Accepted window has invalid media identity")
            if any(type(identity[name]) is not int for name in _IDENTITY_FIELDS
                   if name not in {"candidate_id", "video_sha256"}):
                raise ValueError("Accepted window boundaries and geometry must be integers")
            for name in ("width", "height", "fps", "sample_rate"):
                if identity[name] <= 0 or identity[name] != first[name]:
                    raise ValueError("Accepted windows disagree on geometry or clock")
            if identity["fps"] != delivery.FPS:
                raise ValueError("Accepted window FPS differs from the H3 delivery clock")
            if identity["frame_count"] <= 0:
                raise ValueError("Accepted window has no frames")
            key = _digest(dict(schema=SCHEMA, profile=delivery.ISOLATED_VIDEO_ENCODER_POLICY,
                               settings=self.settings, segment=identity, previous=parent))
            location = _inside(self.cache, "windows", f"w{identity['index']:05d}-{key[:24]}")
            self.windows.append(_Window(segment, key, location))
            parent = key
        self.key = _digest(dict(schema=SCHEMA, manifest_sha256=self.manifest_key,
                                last_window=parent, prefix=self.prefix, final=require_final_segment))
        self.commit = _inside(self.cache, "final", self.key[:32] + ".json")

    @property
    def final_marked(self):
        return bool(self.windows and self.windows[-1].segment.get("is_final_segment"))

    def final(self):
        body = _read_receipt(self.commit)
        if not body or body.get("delivery_sha256") != self.key or not isinstance(body.get("verified"), dict):
            return None
        filename = body.get("filename")
        if not isinstance(filename, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+\.mp4", filename):
            return None
        path = _inside(self.assembled, filename)
        if _matches(path, body.get("output_sha256")):
            return path, body
        return None

    def source(self, window):
        segment = window.segment
        sources = (
            ("accepted", delivery._resolve_inside(self.root, segment["video_path"])),
            ("candidate", _inside(self.root, "candidates", f"segment_{segment['index']:05d}",
                                  segment["candidate_id"], "candidate.mp4")),
        )
        for role, path in sources:
            if _matches(path, segment["video_sha256"]):
                return role, path
        return None

    def plan(self, final, artifacts):
        rows = []
        first_missing, first_build = None, None
        for window, (cached, source) in zip(self.windows, artifacts):
            index = window.segment["index"]
            if cached:
                state = "cache_hit"
            elif source:
                state = "can_build_from_" + source[0]
                if first_build is None:
                    first_build = index
            else:
                state = "blocked_missing_window"
                if first_missing is None:
                    first_missing = index
            rows.append(dict(index=index, state=state, window_sha256=window.key))
        if final:
            action = "reuse_final"
        elif not self.windows or (self.require_final and not self.final_marked):
            action = "accepted_chain_incomplete"
        elif first_missing is not None:
            action = "restore_missing_window"
        elif first_build is not None:
            action = "resume_window_preparation"
        else:
            action = "remux_only"
        return dict(schema=SCHEMA, chain_id=self.manifest["chain_id"],
                    manifest_revision=self.manifest["revision"], delivery_sha256=self.key,
                    final_state="verified" if final else "missing_or_invalid",
                    windows=rows, action=action, first_window_to_prepare=first_build,
                    first_unavailable_window=first_missing,
                    next_unaccepted_window=None if self.final_marked else len(self.windows),
                    sampling_started=False, remote_tasks_started=False, quality_reviewed=False)

    def artifacts(self):
        result = []
        for window in self.windows:
            delivery._interruption_check()
            cached = window.committed()
            result.append((cached, None if cached else self.source(window)))
        return result

    def check_snapshot(self):
        if not self.windows:
            return
        manifest, source = delivery.load_delivery_manifest(self.chain_id)
        if source != "primary" or _digest(manifest) != self.manifest_key:
            raise ValueError("Accepted manifest changed during render-only delivery; retry")


def inspect_redelivery(chain_id, filename_prefix="H3_Long_Video", require_final_segment=True,
                       audio_seam_policy="cosine_bridge", bridge_ms=5.0, crf=18):
    """Read-only plan: no queue, FFmpeg process, or directory creation."""
    run = _Delivery(chain_id, filename_prefix, require_final_segment, audio_seam_policy, bridge_ms, crf)
    plan = run.plan(run.final(), run.artifacts())
    run.check_snapshot()
    return plan


def _build_window(run, window, source, previous):
    import av

    segment = window.segment
    window.location.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pending-", dir=window.location) as temp:
        video, pcm = Path(temp) / "video.mp4", Path(temp) / "audio.f32"
        # Pin the verified source bytes to this build, and never publish from a
        # changing or merely same-named file.
        pinned_source = Path(temp) / "accepted.mp4"
        shutil.copyfile(source, pinned_source)
        if not _matches(pinned_source, segment["video_sha256"]):
            raise ValueError(f"Accepted window {segment['index']} changed during preparation")

        def frames():
            with av.open(str(pinned_source), mode="r") as container:
                for frame in container.decode(video=0):
                    if (frame.width, frame.height) != (segment["width"], segment["height"]):
                        raise ValueError(f"Accepted window {segment['index']} changed resolution")
                    yield np.ascontiguousarray(frame.to_ndarray(format="rgb24")).tobytes()

        delivery._encode_rgb_frames_isolated(
            video, frames, frame_count=segment["frame_count"], width=segment["width"],
            height=segment["height"], fps=segment["fps"], bit_depth=8, crf=run.settings["crf"],
        )
        delivery._strict_validate_mp4(video, require_audio=False)
        with av.open(str(video), mode="r") as container:
            if sum(1 for _ in container.decode(video=0)) != segment["frame_count"]:
                raise ValueError(f"Encoded window {segment['index']} lost frames")
        rate = segment["sample_rate"]
        waveform, info = delivery._decode_audio_exact(pinned_source, rate, window.samples)
        if not np.isfinite(waveform).all():
            raise ValueError(f"Accepted window {segment['index']} has nonfinite audio")
        seam = None
        if previous is not None and run.settings["audio_seam_policy"] == "cosine_bridge":
            waveform, seam = delivery.apply_cosine_bridge(
                previous, waveform, round(run.settings["bridge_ms"] * rate / 1000.0))
        with pcm.open("wb") as handle:
            handle.write(np.ascontiguousarray(waveform.T, dtype="<f4").tobytes())
            handle.flush()
            os.fsync(handle.fileno())
        _fsync(video)
        attempt = "media-" + uuid.uuid4().hex
        final_video, final_pcm = window.files(attempt)
        final_video.parent.mkdir()
        body = dict(window_sha256=window.key, attempt=attempt, audio_samples=window.samples,
                    video_sha256=delivery._sha256_file(video), pcm_sha256=delivery._sha256_file(pcm),
                    decode=info, seam=seam)
        # A crash before the receipt leaves an orphan, never a cache hit.
        os.replace(video, final_video)
        os.replace(pcm, final_pcm)
        _receipt(_inside(window.location, "receipt.json"), body)
        return final_video, final_pcm, body


def _last_sample(pcm):
    with pcm.open("rb") as handle:
        handle.seek(-8, os.SEEK_END)
        return np.frombuffer(handle.read(8), dtype="<f4").copy()


def _mux(run, assets, directory):
    from .h3_av_delivery import _verify_delivery

    first, last = run.windows[0].segment, run.windows[-1].segment
    fps, rate = first["fps"], first["sample_rate"]
    samples, frames = last["audio_end_sample"], last["timeline_end_frame"]
    entries = ["ffconcat version 1.0"]
    listing, joined_pcm, result = (directory / name for name in ("windows.ffconcat", "all.f32", "final.mp4"))
    with joined_pcm.open("wb") as combined:
        boundary_us = 0
        for window, (video, pcm, _) in zip(run.windows, assets):
            delivery._interruption_check()
            part = f"part-{window.segment['index']:05d}.mp4"
            os.link(video, directory / part)
            # Round absolute boundaries, not each duration independently.
            end_us = round(Fraction(window.segment["timeline_end_frame"] * 1_000_000, fps))
            duration_us = end_us - boundary_us
            entries += [f"file '{part}'", f"duration {duration_us // 1_000_000}.{duration_us % 1_000_000:06d}"]
            boundary_us = end_us
            with pcm.open("rb") as source:
                shutil.copyfileobj(source, combined, length=1024 * 1024)
        if combined.tell() != samples * 8:
            raise ValueError("Window PCM lengths differ from the accepted audio boundary")
    listing.write_text("\n".join(entries) + "\n", encoding="ascii")
    # The MP4 movie timescale controls edit-list rounding of the audio endpoint.
    delivery._run_isolated_ffmpeg(
        [delivery.resolve_ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
         "-f", "concat", "-safe", "1", "-i", str(listing),
         "-f", "f32le", "-ar", str(rate), "-ac", "2", "-i", str(joined_pcm),
         "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
         "-af", f"atrim=end_sample={samples}", "-video_track_timescale", str(fps),
         "-movie_timescale", str(math.lcm(fps, rate)), "-movflags", "+faststart", str(result)],
        directory / "mux.log", "resumable window MP4 mux",
    )
    delivery._strict_validate_mp4(result)
    checked = _verify_delivery(result, count=frames, width=first["width"], height=first["height"],
                               fps=fps, rate=rate, samples=samples)
    _fsync(result)
    return result, checked


def redeliver_long_video(chain_id, filename_prefix="H3_Long_Video", require_final_segment=True,
                         audio_seam_policy="cosine_bridge", bridge_ms=5.0, crf=18):
    """Prepare missing windows, then publish one fully decoded and verified final."""
    run = _Delivery(chain_id, filename_prefix, require_final_segment, audio_seam_policy, bridge_ms, crf)
    run.cache.mkdir(parents=True, exist_ok=True)
    with delivery._manifest_lock(run.cache):
        run.check_snapshot()
        final = run.final()
        artifacts = run.artifacts() if not final else []
        if final:
            path, body = final
            run.check_snapshot()
            return str(path), json.dumps({**run.plan(final, []), **body, "reused_final": True})
        plan = run.plan(None, artifacts)
        if plan["action"] == "accepted_chain_incomplete":
            raise ValueError(f"Accepted chain incomplete; next unaccepted window={plan['next_unaccepted_window']}")
        if plan["first_unavailable_window"] is not None:
            raise FileNotFoundError(f"Cannot redeliver: accepted window {plan['first_unavailable_window']} has no verified source or cache")
        previous = None
        assets = []
        for window, (cached, source) in zip(run.windows, artifacts):
            delivery._interruption_check()
            if cached is None:
                cached = _build_window(run, window, source[1], previous)
            assets.append(cached)
            previous = _last_sample(cached[1])
        with tempfile.TemporaryDirectory(prefix=".mux-", dir=run.cache) as temp:
            result, checked = _mux(run, assets, Path(temp))
            output_sha256 = delivery._sha256_file(result)
            with delivery._manifest_lock(run.root):
                run.check_snapshot()
                stem = f"{run.prefix}_r{run.manifest['revision']:04d}_{run.key[:12]}"
                run.assembled.mkdir(parents=True, exist_ok=True)
                path = _inside(run.assembled, stem + ".mp4")
                try:
                    os.link(result, path)
                except FileExistsError:
                    path = _inside(run.assembled, stem + "_" + uuid.uuid4().hex[:12] + ".mp4")
                    os.link(result, path)
                body = dict(filename=path.name, output_sha256=output_sha256, verified=checked)
                _receipt(run.commit, dict(body, delivery_sha256=run.key))
    return str(path), json.dumps(dict(plan, reused_final=False, **body))
