"""ReFrame lossless finalizer and separately marked browser proxy."""

from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import uuid

import numpy as np
import torch

from . import long_video_delivery as media
from .frame_grid import FPS
from .reframe import iter_reframed_rgb, plate_report


def _original_pcm(audio, directory):
    if audio is None:
        return None, None
    if not isinstance(audio, dict):
        raise ValueError("Source audio must be a ComfyUI AUDIO dictionary")
    waveform, rate = audio.get("waveform"), audio.get("sample_rate")
    if (not isinstance(waveform, torch.Tensor) or waveform.ndim != 3 or waveform.shape[0] != 1
            or waveform.shape[1] < 1 or waveform.shape[2] < 1 or waveform.dtype != torch.float32
            or type(rate) is not int or rate <= 0 or not torch.isfinite(waveform).all()):
        raise ValueError("Original PCM must be finite float32 AUDIO [1,channels,samples] at a positive sample rate")
    pcm = np.ascontiguousarray(waveform[0].detach().cpu().T.numpy(), dtype="<f4")
    path = directory / "original.f32"
    with path.open("xb") as stream:
        stream.write(memoryview(pcm).cast("B"))
    return path, {"rate": rate, "samples": pcm.shape[0], "channels": pcm.shape[1],
                  "sample_format": "f32le", "sha256": media._sha256_file(path)}


def _verify_master(path, rgb_sha, count, width, height, audio):
    import av

    digest = hashlib.sha256()
    with av.open(str(path), mode="r") as container:
        if len(container.streams.video) != 1 or len(container.streams.audio) != int(audio is not None):
            raise ValueError("ReFrame master stream count changed")
        video = container.streams.video[0]
        if video.codec_context.name != "ffv1" or video.average_rate != FPS:
            raise ValueError("ReFrame master video codec/clock changed")
        frames = 0
        for frame in container.decode(video):
            if (frame.width, frame.height) != (width, height) or frame.pts is None:
                raise ValueError("ReFrame master frame raster or timestamp changed")
            # Matroska uses millisecond ticks; allow only container rounding.
            if abs(frame.pts * frame.time_base - Fraction(frames, FPS)) > frame.time_base:
                raise ValueError("ReFrame master frame clock changed")
            digest.update(np.ascontiguousarray(frame.to_ndarray(format="rgb24")))
            frames += 1
        if frames != count or digest.hexdigest() != rgb_sha:
            raise ValueError("ReFrame lossless RGB readback failed")
    if audio is not None:
        sound = hashlib.sha256()
        samples = 0
        with av.open(str(path), mode="r") as container:
            stream = container.streams.audio[0]
            if (stream.sample_rate != audio["rate"] or stream.channels != audio["channels"]
                    or stream.codec_context.name != "pcm_f32le"):
                raise ValueError("Original ReFrame PCM format changed")
            for frame in container.decode(stream):
                if (frame.pts is None or abs(frame.pts * frame.time_base
                                            - Fraction(samples, audio["rate"])) > frame.time_base):
                    raise ValueError("Original ReFrame PCM time grid changed")
                samples += frame.samples
                planar_or_packed = frame.to_ndarray()
                if frame.format.is_planar:
                    planar_or_packed = planar_or_packed.T
                sound.update(np.ascontiguousarray(planar_or_packed, dtype="<f4"))
        if samples != audio["samples"] or sound.hexdigest() != audio["sha256"]:
            raise ValueError("Original ReFrame PCM samples changed")


def _encode_master_and_proxy(ffmpeg, work, master, proxy, *, geometry, pcm_path, audio, chunks, digest, label):
    count, width, height = geometry
    args = [ffmpeg, "-nostdin", "-n", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
            "-framerate", str(FPS), "-i", "pipe:0"]
    if audio is not None:
        args += ["-f", "f32le", "-ar", str(audio["rate"]), "-ac", str(audio["channels"]), "-i", str(pcm_path)]
    args += ["-map", "0:v:0", "-c:v", "ffv1", "-level", "3", "-threads", "1", "-pix_fmt", "bgr0"]
    if audio is not None:
        args += ["-map", "1:a:0", "-c:a", "pcm_f32le"]
    media._run_isolated_ffmpeg_with_input(args + [str(master)], work / "master.log", chunks,
        expected_chunks=count, expected_chunk_bytes=width * height * 3, operation=f"{label} lossless master")
    _verify_master(master, digest(), count, width, height, audio)
    media._run_isolated_ffmpeg(
        [ffmpeg, "-nostdin", "-n", "-hide_banner", "-loglevel", "error", "-i", str(master),
         "-map", "0:v:0", "-map", "0:a:0?", "-c:v", "libx264", "-threads", "1", "-pix_fmt", "yuv420p",
         "-crf", "18", "-c:a", "aac", "-movflags", "+faststart", str(proxy)],
        work / "proxy.log", operation=f"{label} browser proxy")
    media._strict_validate_mp4(proxy, require_audio=audio is not None)


def write_reframe_delivery(plate, decoded, source_audio, directory, prefix):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    label = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(prefix))[:32].strip("_-") or "reframe"
    result = directory / (label + "-" + uuid.uuid4().hex[:16])
    meta = plate_report(plate)
    width, height = meta["raster"]
    ffmpeg = media.resolve_ffmpeg()
    with tempfile.TemporaryDirectory(prefix=".reframe-", dir=directory) as temp:
        work = Path(temp)
        staged = work / "export"
        staged.mkdir()
        master = staged / "master.mkv"
        proxy = staged / "review.mp4"
        pcm_path, audio = _original_pcm(source_audio, work)
        rgb8, fixed_source, editable = [hashlib.sha256()], [hashlib.sha256()], [hashlib.sha256()]

        def chunks():
            # The isolated FFmpeg helper may retry a native failure. Each
            # attempt must hash and serve the same complete ordered input.
            rgb8[0], fixed_source[0], editable[0] = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
            for i, frame in enumerate(iter_reframed_rgb(plate, decoded)):
                out = (frame.clamp(0, 1) * 255).round().to(torch.uint8).contiguous().numpy()
                owner = (plate.alpha[i] == 0).numpy()
                fixed = (plate.source[i] * 255).round().to(torch.uint8).numpy()[owner]
                if not np.array_equal(out[owner], fixed):
                    raise ValueError(f"ReFrame changed exact-source pixels on frame {i}")
                rgb8[0].update(out)
                fixed_source[0].update(np.ascontiguousarray(fixed))
                editable[0].update(np.ascontiguousarray(out[~owner]))
                yield out.tobytes()

        _encode_master_and_proxy(ffmpeg, work, master, proxy, geometry=(plate.frames, width, height),
            pcm_path=pcm_path, audio=audio, chunks=chunks, digest=lambda: rgb8[0].hexdigest(), label="ReFrame")
        receipt = {**meta, "schema": "t8.h3.reframe.delivery/v1",
                   "master": {"file": master.name, "sha256": media._sha256_file(master),
                              "decoded_rgb8_sha256": rgb8[0].hexdigest(), "decoded_native_pcm": audio},
                   "preview": {"file": proxy.name, "sha256": media._sha256_file(proxy), "lossy": True},
                   "untouched_source_rgb8_sha256": fixed_source[0].hexdigest(),
                   "editable_region_rgb8_sha256": editable[0].hexdigest(),
                   "untouched_source_exact": True, "generated_audio_used": False, "quality_reviewed": False}
        (staged / "delivery.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if result.exists():
            raise FileExistsError(f"ReFrame delivery target already exists: {result}")
        os.rename(staged, result)
    return result, receipt
