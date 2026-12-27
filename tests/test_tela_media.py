"""End-to-end CPU media checks: real PyAV, standard Comfy VIDEO, no server."""
from fractions import Fraction
from io import BytesIO
import json
import wave

import av
import numpy as np
from PIL import Image
import pytest
import torch
from comfy_api.latest import InputImpl, Types

from h3_audio_t8_pkg.tela_media import audio_wav, decode_mp4, image_png, video_mp4


def test_png_rgb_single_noncontiguous_no_mutation():
    x = torch.linspace(0, 1, 24).reshape(1, 2, 4, 3).transpose(1, 2).requires_grad_()
    before = x.detach().clone()
    with Image.open(BytesIO(image_png(x))) as im:
        assert im.mode == "RGB" and im.size == (2, 4)
        np.testing.assert_array_equal(np.asarray(im), (before[0] * 255).round().numpy())
    assert torch.equal(x, before)


@pytest.mark.parametrize("shape", [(2, 3, 4, 3), (1, 1, 1, 4), (2, 3, 3), (1, 0, 1, 3)])
def test_image_rejects_batch_shape_or_alpha(shape):
    with pytest.raises(ValueError, match="IMAGE"):
        image_png(torch.zeros(shape))


@pytest.mark.parametrize("channels", [1, 2])
def test_audio_is_interleaved_and_input_untouched(channels):
    waveform = torch.tensor([[[-1., .5, 1.], [0., -.5, .25]]])[:, :channels]
    before = waveform.clone()
    with wave.open(BytesIO(audio_wav({"sample_rate": 32000, "waveform": waveform}))) as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (channels, 2, 32000)
        assert wav.getnframes() == 3
        pcm = np.frombuffer(wav.readframes(3), dtype="<i2").reshape(-1, channels)
        expected = np.array([[-32768, 0], [16384, -16384], [32767, 8192]])
        np.testing.assert_array_equal(pcm, expected[:, :channels])
    assert torch.equal(before, waveform)


@pytest.mark.parametrize("shape,rate", [((2, 2, 32), 32000), ((1, 6, 32), 32000),
                                         ((1, 1, 0), 32000), ((1, 1, 2), 0), ((1, 1, 2), 3.5)])
def test_audio_does_not_silently_drop_batches_or_channels(shape, rate):
    with pytest.raises(ValueError, match="AUDIO"):
        audio_wav({"sample_rate": rate, "waveform": torch.ones(shape)})


def test_nonfinite_rejected():
    with pytest.raises(ValueError, match="non-finite"):
        audio_wav({"sample_rate": 32000, "waveform": torch.full((1, 1, 2), float("nan"))})
    with pytest.raises(ValueError, match="non-finite"):
        image_png(torch.full((1, 1, 1, 3), float("inf")))


def _clip(with_audio):
    frames = torch.linspace(0, 1, 6)[:, None, None, None].expand(6, 48, 64, 3).contiguous()
    audio = {"sample_rate": 32000, "waveform": torch.zeros(1, 2, 8000)} if with_audio else None
    components = Types.VideoComponents(images=frames, frame_rate=Fraction(24), audio=audio)
    return InputImpl.VideoFromComponents(components)


def _read(blob, width=64, height=48, frames=6):
    return decode_mp4(blob, expected_width=width, expected_height=height, expected_frames=frames)


@pytest.mark.parametrize("with_audio", [True, False])
def test_end_to_end_standard_save_video(tmp_path, monkeypatch, with_audio):
    from comfy_extras import nodes_video

    src = _clip(with_audio)
    before = src.get_components().images.clone()
    blob = video_mp4(src)
    assert torch.equal(src.get_components().images, before)
    video, details = _read(blob)
    assert isinstance(video, InputImpl.VideoFromFile)
    assert json.loads(json.dumps(details)) == details
    assert (details["fps"], details["frames"], details["duration_seconds"]) == (24., 6, .25)
    assert details["has_audio"] is with_audio
    assert details["audio_sample_rate"] == (32000 if with_audio else None)
    assert details["audio_channels"] == (2 if with_audio else 0)
    assert (details["audio_samples"] > 0) is with_audio
    assert video.get_stream_source().read() == blob
    assert video.get_dimensions() == (64, 48) and video.get_frame_count() == 6
    components = video.get_components()
    assert components.images.shape == before.shape
    assert (components.audio is not None) is with_audio
    assert float(components.images[-1].mean()) > float(components.images[0].mean()) + .9

    monkeypatch.setattr(nodes_video.folder_paths, "get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr(nodes_video.args, "disable_metadata", True)
    nodes_video.SaveVideo.execute(video, "tela", "mp4")
    saved, = tmp_path.glob("*.mp4")
    _, again = _read(saved.read_bytes())
    assert again["frames"] == 6 and again["has_audio"] is with_audio


def test_uploaded_video_keeps_media_not_private_workflow_tags():
    buf = BytesIO()
    _clip(True).save_to(buf, format=Types.VideoContainer.MP4, metadata={"workflow": "private-workflow-546"})
    assert b"private-workflow-546" in buf.getvalue()
    clean = video_mp4(InputImpl.VideoFromFile(buf))
    assert b"private-workflow-546" not in clean
    assert _read(clean)[1]["has_audio"]
    with pytest.raises(ValueError, match="VIDEO"):
        video_mp4("file.mp4")


def test_dimensions_count_and_truncation_checked():
    blob = video_mp4(_clip(False))
    for fail in (b"", b"<html></html>", b"\0\0\0\x18ftypisom", blob[:len(blob)//2]):
        with pytest.raises(ValueError, match="MP4"):
            _read(fail)
    with pytest.raises(ValueError, match="dimensions"):
        _read(blob, width=48)
    for frames in (5, 7):
        with pytest.raises(ValueError, match="frames"):
            _read(blob, frames=frames)


def test_multi_video_output_is_not_implicitly_selected():
    data = BytesIO()
    with av.open(data, mode="w", format="mp4") as out:
        streams = [out.add_stream("libx264", rate=24) for _ in range(2)]
        for stream in streams:
            stream.width, stream.height = 64, 48
        for stream in streams:
            frame = av.VideoFrame.from_ndarray(np.zeros((48, 64, 3), dtype=np.uint8), format="rgb24")
            out.mux(stream.encode(frame))
            out.mux(stream.encode())
    with pytest.raises(ValueError, match="video track"):
        _read(data.getvalue(), frames=1)


def test_upload_honors_comfy_trim_instead_of_ignoring_edits():
    src, _ = _read(video_mp4(_clip(False)))
    trimmed = src.as_trimmed(start_time=2 / 24, duration=3 / 24)
    assert trimmed is not None
    _, info = _read(video_mp4(trimmed), frames=3)
    assert info["duration_seconds"] == pytest.approx(3 / 24)


def test_readback_interrupt_is_propagated(monkeypatch):
    from comfy import model_management

    data = video_mp4(_clip(True))

    def interrupt():
        raise model_management.InterruptProcessingException()

    monkeypatch.setattr(model_management, "throw_exception_if_processing_interrupted", interrupt)
    with pytest.raises(model_management.InterruptProcessingException):
        _read(data)


@pytest.mark.parametrize("with_audio", [True, False])
def test_forced_single_mp4_requires_an_actual_track_without_a_second_decode(with_audio):
    from h3_audio_t8_pkg.tela_plan import build, references

    refs = references(video=_clip(with_audio))
    args = dict(prompt="test", width=896, height=512, frames=73, seed=12, refs=refs)
    if with_audio:
        assert build(**args, audio="forced").fields["audio"] == "forced"
    else:
        with pytest.raises(ValueError, match="forced.*音轨"):
            build(**args, audio="forced")
        assert build(**args, audio="generate").media == list(refs)
        assert build(**args, audio="none").media == list(refs)


@pytest.mark.parametrize("fps,samples,delay,expected", [
    (24, 32000, 0, None), (24, 6400, 0, "终点"),
    (24, 32000, 32000, "起点"), (12, 32000, 0, "帧率"),
])
def test_timing_diagnostics_preserve_encoded_movie(fps, samples, delay, expected):
    buf = BytesIO()
    with av.open(buf, mode="w", format="mp4") as out:
        video = out.add_stream("libx264", rate=fps)
        video.width, video.height, video.pix_fmt = 64, 48, "yuv420p"
        audio = out.add_stream("aac", rate=32000)
        audio.layout = "mono"
        for i in range(24):
            picture = av.VideoFrame.from_ndarray(np.full((48, 64, 3), i, np.uint8), format="rgb24")
            picture.pts = i
            out.mux(video.encode(picture))
        out.mux(video.encode())
        frame = av.AudioFrame.from_ndarray(np.zeros((1, samples), np.float32), format="fltp", layout="mono")
        frame.sample_rate = 32000
        frame.time_base = Fraction(1, 32000)
        frame.pts = delay
        out.mux(audio.encode(frame))
        out.mux(audio.encode())
    data = buf.getvalue()
    result, info = _read(data, frames=24)
    timing = info["timing"]
    assert result.get_stream_source().getvalue() == data
    assert timing["video_end_s"] == pytest.approx(24 / fps)
    assert abs(timing["audio_minus_video_start_s"] - delay / 32000) < .05
    if expected is None:
        assert timing["warnings"] == []
    else:
        assert any(expected in w for w in timing["warnings"])
