"""CPU coverage of the T8 media boundary. Only diffusion is stubbed."""
from contextlib import contextmanager
from fractions import Fraction
import inspect
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

import av
import pytest
import torch
from comfy_api.latest import InputImpl, Types

from h3_audio_t8_pkg import moback as mb
from h3_audio_t8_pkg.nodes_moback import MiniMaxH3MoBackAnchorsT8 as Anchors
from h3_audio_t8_pkg.nodes_moback import MiniMaxH3MoBackEditT8 as Edit
from h3_audio_t8_pkg.nodes_moback import _check_export, _video_output


SPEC = SimpleNamespace(high_path=Path("high"), low_path=Path("low"))


def frames(n=5, height=32, width=48):
    return torch.zeros(n, height, width, 3)


def sound(channels=1, samples=48000):
    return {"sample_rate": 48000, "waveform": torch.zeros(1, channels, samples)}


@pytest.fixture
def copy_diffusion(monkeypatch):
    calls = []

    def copy(spec, **kw):
        calls.append(kw)
        return torch.nan_to_num(kw["source_frames"])

    monkeypatch.setattr(mb, "infer", copy)
    return calls


def edit(images, **kwargs):
    return Edit.execute(SPEC, mb.MODES[0], "scene", images=images, fps=25, **kwargs).result


@pytest.mark.parametrize("kind", ["source", "ref", "audio"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_bad_media_rejected_before_diffusion(copy_diffusion, kind, bad):
    images, guide, track = frames(), frames(1), sound()
    {"source": images, "ref": guide, "audio": track["waveform"]}[kind].view(-1)[0] = bad
    with pytest.raises(ValueError, match="非有限"):
        Edit.execute(SPEC, mb.MODES[2], "scene", images=images, audio=track, reference_images=guide)
    assert not copy_diffusion


def test_only_selected_media_checked(copy_diffusion):
    images, track = frames(), sound()
    images[0] = float("nan")
    track["waveform"][..., 0] = float("inf")
    with pytest.raises(ValueError, match="非有限"):
        Anchors.execute("0", images=images)
    refs, ids = Anchors.execute("4，2", images=images).result
    assert ids == "4,2" and torch.isfinite(refs).all()
    output = edit(images, start=1, audio=track)[0].get_components()
    assert torch.isfinite(output.audio["waveform"]).all()
    assert len(output.images) == 4


@pytest.mark.parametrize("value", [float("nan"), float("inf"), None, -1, 1.5])
def test_invalid_audio_rate(copy_diffusion, value):
    with pytest.raises(ValueError, match="采样率"):
        edit(frames(), audio=dict(sound(), sample_rate=value))
    assert not copy_diffusion


def test_stride_tail_and_audio_use_distinct_clocks(copy_diffusion):
    source = frames(49)
    audio = sound(channels=2, samples=120000)
    audio["waveform"][..., 94080:] = 1
    output, images, fps, report = edit(source, stride=2, audio=audio)
    comp = output.get_components()
    assert fps == 12.5 and comp.frame_rate == Fraction(25, 2) and len(images) == 25
    assert comp.audio["waveform"].shape == (1, 2, 94080)
    assert not torch.count_nonzero(comp.audio["waveform"])
    info = json.loads(report)
    assert info["tail_hold_seconds"] == pytest.approx(.04)
    assert info["audio_samples"] == 94080


def test_stride_that_would_round_native_rate_to_zero(copy_diffusion):
    with pytest.raises(ValueError, match="帧率"):
        edit(frames(), stride=65536)
    assert not copy_diffusion


@pytest.mark.parametrize("height,width", [(31, 48), (32, 47), (31, 47), (32, 48)])
def test_mp4_roundtrip_preserves_dimensions(copy_diffusion, height, width):
    if "libx264" not in av.codecs_available:
        pytest.skip("H.264 encoder unavailable")
    output, images, _, report = edit(frames(5, height, width), audio=sound())
    assert images.shape == (5, height, width, 3)
    buf = BytesIO()
    output.save_to(buf, format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264)
    buf.seek(0)
    with av.open(buf) as container:
        stream = container.streams.video[0]
        assert stream.frames == 5 and stream.average_rate == 25
        assert (stream.width, stream.height) == output.get_dimensions()
        if "chroma_subsampling" in inspect.signature(InputImpl.VideoFromComponents).parameters:
            assert (stream.width, stream.height) == (width, height)
        assert len(container.streams.audio) == 1
    assert json.loads(report)["width"] == width


def test_older_core_preserves_image_and_pads_only_video():
    images = frames(5, 31, 47)
    images[:, -1, -1] = .6
    comp = Types.VideoComponents(images=images, frame_rate=Fraction(25))
    output = _video_output(lambda value: value, comp)
    assert images.shape[1:3] == (31, 47)
    assert output.images.shape[1:3] == (32, 48)
    assert torch.equal(output.images[:, -1, -1], images[:, -1, -1])


def test_multichannel_is_never_silently_downmixed():
    class StereoFallback:
        @staticmethod
        def save_to(waveform):
            return {1: "mono", 2: "stereo", 6: "5.1"}.get(waveform.shape[0], "stereo")

    for channels in (1, 2, 6):
        _check_export(StereoFallback, Fraction(25), sound(channels))
    track = sound(4)
    with pytest.raises(ValueError, match="4 声道"):
        _check_export(StereoFallback, Fraction(25), track)
    _check_export(object(), Fraction(25), track)
    assert mb.audio_segment(track, Fraction(25), 0, 2)["waveform"].shape == (1, 4, 3840)


def test_four_channel_preflight_matches_native_writer(copy_diffusion):
    if "libx264" not in av.codecs_available:
        pytest.skip("H.264 encoder unavailable")
    track = sound(4)
    video = InputImpl.VideoFromComponents(
        Types.VideoComponents(images=frames(), frame_rate=Fraction(25), audio=track))
    try:
        video.save_to(BytesIO(), format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264)
    except ValueError as exc:
        if "Expected planar" not in str(exc):
            raise
        with pytest.raises(ValueError, match="4 声道"):
            edit(frames(), audio=track)
        assert not copy_diffusion
    else:
        assert edit(frames(), audio=track)[0].get_components().audio["waveform"].shape[1] == 4


@pytest.mark.parametrize("target_supports_bf16", [True, False])
def test_bf16_is_checked_on_selected_device(monkeypatch, target_supports_bf16):
    from comfy import model_management as mm
    from h3_audio_t8_pkg import moback_vendor

    selected = torch.device("cuda:1")
    devices = [torch.device("cuda:0")]
    checked, called = [], []

    @contextmanager
    def activate(device):
        devices.append(device)
        try:
            yield
        finally:
            devices.pop()

    def supports():
        checked.append(devices[-1])
        return target_supports_bf16 if devices[-1] == selected else not target_supports_bf16

    fake = SimpleNamespace(MODEL_CACHE={}, run_moback_edit=lambda spec, device: called.append(device))
    monkeypatch.setattr(moback_vendor, "runtime", fake, raising=False)
    monkeypatch.setattr(mm, "get_torch_device", lambda: selected)
    monkeypatch.setattr(mm, "soft_empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "device", activate)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", supports)
    if target_supports_bf16:
        mb.infer(SPEC)
    else:
        with pytest.raises(RuntimeError, match="BF16"):
            mb.infer(SPEC)
    assert checked == [selected]
    assert called == ([selected] if target_supports_bf16 else [])
    assert devices == [torch.device("cuda:0")]
