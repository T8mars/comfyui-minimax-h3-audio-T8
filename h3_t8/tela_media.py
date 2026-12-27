"""In-memory Comfy media boundary for the optional Tela client. No path uploads."""
from __future__ import annotations

from io import BytesIO
from numbers import Integral
import wave


def _samples(tensor, name):
    import torch

    if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point() or not tensor.numel():
        raise ValueError(f"{name} must contain a nonempty floating-point tensor")
    if not torch.isfinite(tensor).all().item():
        raise ValueError(f"{name} contains non-finite samples")
    return tensor.detach()


def image_png(image) -> bytes:
    """One reference per call: never silently choose a frame or drop alpha."""
    from PIL import Image

    image = _samples(image, "IMAGE")
    if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] != 3:
        raise ValueError("Expected one RGB IMAGE [1, height, width, 3]")
    rgb = (image[0].float().clamp(0, 1) * 255).round().byte().cpu().numpy()
    with BytesIO() as buf:
        Image.fromarray(rgb).save(buf, format="PNG")
        return buf.getvalue()


def audio_wav(audio) -> bytes:
    """Serialize one Comfy clip as interleaved LE PCM16, retaining its sample rate."""
    if not isinstance(audio, dict):
        raise ValueError("Expected an AUDIO dictionary")
    rate = audio.get("sample_rate")
    if isinstance(rate, bool) or not isinstance(rate, Integral) or rate <= 0:
        raise ValueError("AUDIO sample_rate must be a positive integer")
    x = _samples(audio.get("waveform"), "AUDIO")
    if x.ndim != 3 or x.shape[0] != 1 or x.shape[1] not in (1, 2):
        raise ValueError("Expected one mono/stereo AUDIO waveform [1, channels, samples]")
    channels = x.shape[1]
    if rate * channels * 2 > 0xFFFFFFFF or 36 + x.numel() * 2 > 0xFFFFFFFF:
        raise ValueError("AUDIO exceeds the RIFF/WAV field range")
    pcm = (x[0].T.float().clamp(-1, 1) * 32768).round().clamp(-32768, 32767)
    with BytesIO() as buf:
        with wave.open(buf, "wb") as wav:
            wav.setnchannels(channels)
            wav.setsampwidth(2)
            wav.setframerate(int(rate))
            wav.writeframes(pcm.cpu().numpy().astype("<i2").tobytes())
        return buf.getvalue()


def _tracks(container):
    video, audio = container.streams.video, container.streams.audio
    if len(video) != 1 or len(audio) > 1:
        raise ValueError("Tela MP4 requires exactly one video track and at most one audio track")
    return video[0], audio[0] if audio else None


def has_audio_track(data: bytes) -> bool:
    """Header-only check when an MP4 is the sole forced soundtrack."""
    import av

    try:
        with av.open(BytesIO(data), format="mov",
                     options={"enable_drefs": "0", "use_absolute_path": "0"}) as source:
            _, audio = _tracks(source)
            return audio is not None
    except av.error.FFmpegError as exc:
        raise ValueError("forced 音频的 MP4 参考不可读。") from exc


def video_mp4(video) -> bytes:
    """Honor active edits via save_to, then drop workflow tags and unrelated tracks."""
    import av
    from comfy_api.latest import Types

    if not callable(getattr(video, "save_to", None)):
        raise ValueError("Expected a Comfy VIDEO with save_to, not a file path")
    with BytesIO() as src, BytesIO() as clean:
        video.save_to(src, format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264)
        src.seek(0)
        # Comfy can preserve prompt, workflow and other private tags when remuxing.
        # Copy only AV packets, not a second RGB decode or a direct source-file upload.
        with av.open(src, format="mov") as source, av.open(clean, "w", format="mp4") as target:
            v, a = _tracks(source)
            tracks = (v, a) if a is not None else (v,)
            outputs = {}
            for track in tracks:
                if hasattr(target, "add_stream_from_template"):
                    stream = target.add_stream_from_template(track)
                else:
                    stream = target.add_stream(template=track)
                stream.metadata.clear()
                outputs[track.index] = stream
            seen = set()
            for packet in source.demux(*tracks):
                if not packet.size:  # decoder flush packet
                    continue
                if packet.is_corrupt or packet.dts is None:
                    raise ValueError("Invalid packet in VIDEO input")
                seen.add(packet.stream.index)
                packet.stream = outputs[packet.stream.index]
                target.mux(packet)
            if seen != outputs.keys():
                raise ValueError("Empty VIDEO or audio track")
        return clean.getvalue()


def decode_mp4(data: bytes, *, expected_width: int, expected_height: int, expected_frames: int):
    """Strictly read back a render once, retaining only its encoded bytes for SaveVideo."""
    import av
    from comfy_api.latest import InputImpl
    from comfy.model_management import throw_exception_if_processing_interrupted

    if not isinstance(data, bytes) or data[4:8] != b"ftyp":
        raise ValueError("Tela returned no MP4 file-type header")
    source = BytesIO(data)
    try:
        # Force a self-contained ISO movie; never auto-probe playlists or external files.
        with av.open(source, format="mov", options={"enable_drefs": "0", "use_absolute_path": "0"}) as file:
            v, a = _tracks(file)
            width, height = v.width, v.height
            if (width, height) != (expected_width, expected_height):
                raise ValueError(f"Tela dimensions {width}x{height}, expected {expected_width}x{expected_height}")
            fps = v.average_rate
            if not fps or fps <= 0:
                raise ValueError("Tela MP4 lacks a valid video frame rate")
            frames = audio_samples = 0
            last_pts = None
            tracks = (v, a) if a is not None else (v,)
            for packet in file.demux(*tracks):
                if packet.is_corrupt:
                    raise ValueError("Corrupt Tela MP4 packet")
                for frame in packet.decode():
                    if frame.is_corrupt:
                        raise ValueError("Corrupt Tela MP4 frame")
                    if isinstance(frame, av.AudioFrame):
                        audio_samples += frame.samples
                        continue
                    if frame.pts is None or (last_pts is not None and frame.pts <= last_pts):
                        raise ValueError("Missing or unordered Tela video timestamps")
                    if frames % 16 == 0:
                        throw_exception_if_processing_interrupted()
                    last_pts = frame.pts
                    if (frame.width, frame.height) != (width, height):
                        raise ValueError("Tela video dimensions changed within the clip")
                    frames += 1
                    if frames > expected_frames:
                        raise ValueError(f"Tela returned more than {expected_frames} frames")
            if not frames or frames != expected_frames:
                raise ValueError(f"Tela returned {frames} frames, expected {expected_frames}")
            if a is not None and not audio_samples:
                raise ValueError("Tela returned an empty audio track")
            duration = v.duration * v.time_base if v.duration and v.duration > 0 else frames / fps
            metadata = {
                "width": width, "height": height, "frames": frames, "fps": float(fps),
                "duration_seconds": float(duration), "video_codec": v.codec_context.name,
                "has_audio": a is not None, "audio_samples": audio_samples,
                "audio_codec": a.codec_context.name if a is not None else None,
                "audio_sample_rate": a.rate if a is not None else None,
                "audio_channels": a.channels if a is not None else 0,
            }
    except av.error.FFmpegError as exc:
        raise ValueError("Unreadable or incomplete Tela MP4") from exc
    source.seek(0)
    return InputImpl.VideoFromFile(source), metadata
