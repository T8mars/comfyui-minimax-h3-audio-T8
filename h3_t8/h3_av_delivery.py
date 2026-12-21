"""Atomic 24fps H3 IMAGE/AUDIO output using the established isolated encoder."""

import hashlib
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from . import long_video_delivery as delivery
from .av_failure import cleanup_note, error_hint, failure_boundary
from .h3_world_advanced import _normalize_output_audio, _mux_h3_world_audio
from .director_media import delivery_readback, source_timing


OUTPUT_MODES = ("legacy", "bt709_sdr")


def _srgb_to_bt709_rgb8():
    """sRGB EOTF then BT.709 OETF, one bounded LUT for our RGB24 input."""
    s = np.arange(256, dtype=np.float64) / 255
    linear = np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055) ** 2.4)
    signal = np.where(linear < .018, 4.5 * linear, 1.099 * linear ** .45 - .099)
    return np.rint(np.clip(signal, 0, 1) * 255).astype(np.uint8)


def _verify_delivery(path, *, count, width, height, fps, rate, samples, output_mode="legacy"):
    """Bind actual native display/format and both clocks before publication."""
    from fractions import Fraction

    readback = delivery_readback(path)
    measured, video, sound = readback["media"], readback["video"], readback["audio"]
    if any(measured[key] != expected for key, expected in (
            ("frames", count), ("width", width), ("height", height), ("fps", fps),
            ("has_audio", True), ("audio_rate", rate), ("audio_channels", 2))):
        raise ValueError("AV delivery geometry/rate differs from the requested IMAGE/AUDIO")
    if (measured["video_codec"], video["pixel_format"], video["bit_depth"], sound["codec"]) != (
            "h264", "yuv420p", 8, "aac"):
        raise ValueError("AV delivery actual H.264/AAC or 8-bit 4:2:0 format differs")
    if (video["sample_aspect_ratio"] != {"num": 1, "den": 1} or video["stream_rotate_tag"] or
            video["display_rotation_degrees"] not in (None, 0)):
        raise ValueError("AV delivery changed display aspect or orientation")
    if sound["channels"] != ["FL", "FR"]:
        raise ValueError("AV delivery actual stereo layout differs")
    if output_mode == "bt709_sdr" and video["colour_codes"] != {
            "matrix": 1, "primaries": 1, "transfer": 1, "range": 1}:
        raise ValueError("AV delivery did not decode as requested limited-range BT.709 SDR")
    def exact(pair):
        return Fraction(pair["num"], pair["den"])

    if (exact(video["first_time"]) != 0 or exact(video["frame_rate"]) != fps or
            abs(exact(video["end_time"]) - Fraction(count, 24)) > exact(video["container_time_base"]) or
            exact(sound["first_time"]) != 0 or exact(sound["decoded_end_time"]) != Fraction(sound["decoded_samples"], rate)):
        raise ValueError("AV delivery decoded PTS or PCM endpoint differs")
    # AAC decoders expose the padded final frame. This is codec padding, not
    # permission to lose a source sample or append a second silent clip.
    padding = measured["audio_samples"] - samples
    if not 0 <= padding < 1024:
        raise ValueError("AV delivery decoded PCM length differs beyond one AAC frame of padding")
    timing = source_timing(path)
    tracks = timing["streams"]
    if len(tracks) != 2 or {row["kind"] for row in tracks} != {"video", "audio"}:
        raise ValueError("AV delivery must contain exactly one video and one audio track")
    for row in tracks:
        if row["start_pts"] != 0 or row["duration_pts"] is None:
            raise ValueError("AV delivery timeline must have a measured zero origin and end")
        tick = Fraction(row["timebase"]["num"], row["timebase"]["den"])
        expected = Fraction(count, 24) if row["kind"] == "video" else Fraction(samples, rate)
        if abs(row["duration_pts"] * tick - expected) > tick:
            raise ValueError("AV delivery presentation endpoint differs from the requested interval")
    return {"decoded": measured, "source_timing": timing, "actual_format": readback,
            "logical_audio_samples": samples, "aac_decode_padding_samples": padding,
            "full_decode_verified": True, "quality_reviewed": False}


def _validate_video_input(images, fps, crf):
    if not isinstance(images, torch.Tensor) or images.ndim != 4:
        raise ValueError("IMAGE must be [frames,height,width,channels]")
    count, height, width, channels = images.shape
    if min(count, height, width) <= 0 or width % 2 or height % 2 or channels not in (3, 4):
        raise ValueError("H3 safe output requires nonempty even-size RGB/RGBA frames")
    if fps != 24:
        raise ValueError("H3 safe output requires 24 fps")
    if isinstance(crf, bool) or not isinstance(crf, int) or not 0 <= crf <= 51:
        raise ValueError("crf must be an integer from 0 to 51")
    return count, height, width


def _prepare_audio(audio, count, fps, preserve_audio_length):
    if not isinstance(audio, dict):
        raise ValueError("AUDIO mapping required")
    rate = audio.get("sample_rate")
    if isinstance(rate, bool) or not isinstance(rate, int) or rate <= 0:
        raise ValueError("invalid AUDIO sample rate")
    if type(preserve_audio_length) is not bool:
        raise ValueError("preserve_audio_length must be a boolean")
    expected_samples = math.ceil(count * rate / fps)
    waveform = audio.get("waveform")
    if not isinstance(waveform, torch.Tensor) or waveform.ndim != 3:
        raise ValueError("AUDIO waveform must be [batch,channels,samples]")
    samples = int(waveform.shape[-1])
    if not samples:
        raise ValueError("AUDIO must be nonempty; provide explicit silence for a silent track")
    if preserve_audio_length:
        if samples > expected_samples:
            raise ValueError("Preserved AUDIO must be nonempty and fit inside the video interval")
        expected_samples = samples
    # AAC decode can yield finite float peaks above full scale. They do not
    # prove the source was hard-clipped, and f32le accepts those exact samples.
    # Preserve them instead of rejecting, limiting or normalizing the source.
    # The shared helper's historical H3-World clipping default stays unchanged.
    audio_array, rate, audio_report = _normalize_output_audio(
        audio, expected_samples=expected_samples, clip_amplitude=False)
    amplitude_report = {
        "policy": "preserve_finite_float32_samples",
        "source_peak_abs": float(np.max(np.abs(audio_array), initial=0.)),
        "above_full_scale_sample_values": int(np.count_nonzero(np.abs(audio_array) > 1.)),
        "gain_applied": 1.0,
        "clipped_by_this_saver": False,
        "scope": "pre-encoder f32le; lossy AAC does not promise decoded PCM identity",
    }
    return audio_array, rate, audio_report, amplitude_report, expected_samples


def save_h3_av_safe(images, audio, output, fps=24, crf=18, preserve_audio_length=False, *, output_mode="legacy"):
    with failure_boundary("delivery_input", "invalid_media_input", target=output, component="IMAGE"):
        count, height, width = _validate_video_input(images, fps, crf)
        if output_mode not in OUTPUT_MODES:
            raise ValueError("unknown AV output_mode; use legacy or bt709_sdr")
    with failure_boundary("output_path", "invalid_output_path", target=output, component="MP4"):
        output = Path(output).resolve()
        if output.suffix.lower() != ".mp4":
            raise ValueError("H3 safe output must be a new MP4")
        if output.exists():
            raise error_hint(ValueError("H3 safe output must be a new MP4"), "output_exists", file=output)
    with failure_boundary("delivery_input", "invalid_media_input", target=output, component="AUDIO"):
        audio_array, rate, audio_report, amplitude_report, expected_samples = _prepare_audio(
            audio, count, fps, preserve_audio_length)
    rgb_hash = hashlib.sha256()
    encoder_rgb_hash = hashlib.sha256()
    transfer_lut = _srgb_to_bt709_rgb8() if output_mode == "bt709_sdr" else None
    clamped_values = 0
    first_rgb = last_rgb = None

    def chunks():
        nonlocal rgb_hash, encoder_rgb_hash, clamped_values, first_rgb, last_rgb
        # Isolated encoder can replay the chunk factory after a process failure.
        # A successful receipt must not contain the failed attempt's digest.
        rgb_hash, encoder_rgb_hash, clamped_values = hashlib.sha256(), hashlib.sha256(), 0
        first_rgb = last_rgb = None
        for index, frame in enumerate(images):
            with failure_boundary("delivery_input", "invalid_media_input", target=output, component="IMAGE"):
                rgb = frame[..., :3].detach().float().cpu()
                if not torch.isfinite(rgb).all():
                    raise ValueError("nonfinite IMAGE")
                clamped_values += int(torch.count_nonzero((rgb < 0) | (rgb > 1)))
                raw = (rgb.clamp(0, 1) * 255).round().to(torch.uint8).contiguous().numpy().tobytes()
                if first_rgb is None:
                    first_rgb = hashlib.sha256(raw).hexdigest()
                if index == count - 1:
                    last_rgb = hashlib.sha256(raw).hexdigest()
                rgb_hash.update(raw)
                encoded = raw if transfer_lut is None else transfer_lut[np.frombuffer(raw, dtype=np.uint8)].tobytes()
                encoder_rgb_hash.update(encoded)
                del rgb, raw
            yield encoded
            del encoded

    with failure_boundary("temporary_workspace", "workspace_failed", file=output.parent, target=output):
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix=".h3-av-encode-", dir=output.parent)
    primary_error = None
    cleanup_warning = None
    try:
        temp = Path(temporary.name)
        video, raw_audio, combined = temp / "video.mp4", temp / "audio.f32le", temp / "combined.mp4"
        with failure_boundary("encode_video", "encode_failed", file=video, target=output, component="FFmpeg"):
            choice = {} if output_mode == "legacy" else {"output_mode": output_mode}
            delivery._encode_rgb_frames_isolated(video, chunks, frame_count=count, width=width,
                                                height=height, fps=fps, bit_depth=8, crf=crf, **choice)
        with failure_boundary("verify_video", "verification_failed", file=video, target=output, component="FFmpeg"):
            delivery._strict_validate_mp4(video, require_audio=False)
        with failure_boundary("write_audio", "audio_write_failed", file=raw_audio, target=output):
            delivery._write_planar_audio_raw(raw_audio, audio_array)
        with failure_boundary("mux_av", "mux_failed", file=combined, target=output, component="FFmpeg"):
            _mux_h3_world_audio(video, raw_audio, combined, sample_rate=rate, duration_seconds=count / fps)
        with failure_boundary("verify_av", "verification_failed", file=combined, target=output):
            delivery._strict_validate_mp4(combined, require_audio=True)
            verification = _verify_delivery(combined, count=count, width=width, height=height,
                                            fps=fps, rate=rate, samples=expected_samples, output_mode=output_mode)
            # The digest is from this verified inode before publication. If the
            # read fails there is no final output; after linking, no second read
            # can turn a successful commit into a falsely failed submission.
            output_digest = delivery._sha256_file(combined)
        with failure_boundary("publish_av", "publish_failed", file=output, target=output):
            # Windows cannot fsync a read-only handle. Flush only the owned file.
            with combined.open("r+b") as handle:
                os.fsync(handle.fileno())
            # Same-volume publication cannot overwrite a concurrent producer.
            os.link(combined, output)
    except BaseException as error:
        primary_error = error
        raise
    finally:
        try:
            temporary.cleanup()
        except Exception as error:
            # A post-commit directory cleanup issue is not a media failure, but
            # must not be silent. On failure, preserve the original error.
            cleanup_warning = cleanup_note(primary_error, error, temporary.name)
    result = {"schema": "t8.h3.safe_av_output.v1", "status": "pass",
            "encoder_policy": delivery.ISOLATED_VIDEO_ENCODER_POLICY,
            "source_rgb8_sha256": rgb_hash.hexdigest(), "frames": count, "width": width,
            "source_pcm_f32_sha256": hashlib.sha256(audio_array.tobytes()).hexdigest(),
            "height": height, "fps": fps, "crf": crf, "audio": audio_report,
            "audio_amplitude": amplitude_report,
            "output_mode": output_mode,
            "source_to_encoder": {
                "source_size": [width, height], "source_channels": int(images.shape[-1]),
                "resized": False, "cropped": False, "rotation_applied": False,
                "alpha_discarded": images.shape[-1] == 4, "hdr_conversion": False,
                "rgb_values_clamped_to_unit_range": clamped_values,
                "encoder_rgb24_sha256": encoder_rgb_hash.hexdigest(),
                "first_rgb24_sha256": first_rgb,
                "last_rgb24_sha256": last_rgb,
                "colour_transform": ("full-range sRGB to limited-range BT.709 SDR (transfer and matrix)"
                                     if output_mode == "bt709_sdr" else "legacy encoder; no claimed colour profile"),
                "lossy_video_and_audio": True,
            },
            "delivery_verification": verification,
            "output_sha256": output_digest, "output": str(output)}
    if cleanup_warning:
        result["cleanup_warning"] = cleanup_warning
    return result
