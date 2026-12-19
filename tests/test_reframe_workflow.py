from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest
import torch

from h3_audio_t8_pkg.core import empty_av_latent, nested_av_parts
from h3_audio_t8_pkg.reframe import bind_reframe_latent, cell_noise_mask, conditioning_inputs, iter_reframed_rgb
from h3_audio_t8_pkg.reframe import native_temporal_groups, plate_report, prepare_reframe_plate
from h3_audio_t8_pkg.reframe_delivery import write_reframe_delivery
from h3_audio_t8_pkg.reframe_decode import decode_reframe_file


def plates(frames=5, w=896, h=512):
    colors = torch.full((frames, h, w, 3), 25 / 255)
    hole = torch.zeros(frames, h, w)
    for index in range(frames):
        hole[index, 250:282, 400+index:432+index] = 1
    blend = torch.zeros_like(hole)
    blend[:, 245:250, 400:440] = .25
    protected = torch.zeros_like(hole)
    protected[:, 248:251, 420:424] = 1
    return colors, hole, blend, protected


def test_temporal_spatial_grid_last_visible_group_and_padding():
    assert native_temporal_groups(22) == ((0,1),(1,5),(5,9),(9,13),(13,17),(17,18),(18,22))
    assert native_temporal_groups(56)[-2:] == ((51,52),(52,56))
    with pytest.raises(ValueError, match="aligned"):
        native_temporal_groups(21)
    rgb, hole, _, _ = plates(frames=18, w=64, h=64)
    hole.zero_()
    hole[4, 31, 31] = 1
    hole[17, 32, 32] = 1
    plate = prepare_reframe_plate(rgb, hole, 24.)
    mask = cell_noise_mask(plate)[0,0]
    assert plate.model_frames == 22 and mask.shape == (7,4,4)
    assert mask[1,:2,:2].sum() == 4 and mask[1].sum() == 4
    assert mask[5:,2:,2:].sum() == 8 and mask.sum() == 12
    assert torch.equal(plate.model_plate[17], plate.model_plate[21])


def test_rough_plate_true_holes_feather_protection_and_model_grid():
    rough, hole, feather, keep = plates()
    untouched = rough.clone()
    plate = prepare_reframe_plate(rough, hole, 24, feather, keep)
    assert plate_report(plate)["raster"] == [896,512]
    assert torch.equal(rough, untouched) and torch.equal(plate.model_plate[~hole.bool()], rough[~hole.bool()])
    assert torch.all(plate.model_plate[hole.bool()] == 128./255)
    assert plate.alpha[0,249,420] == 0 and plate.alpha[0,250,420] == 1
    ref = conditioning_inputs(plate, 768)
    assert ref.shape == (5,438,768,3)
    inputs, _ = empty_av_latent(896,512,5)
    template, audio = nested_av_parts(inputs)

    class FakeVAE:
        def encode(self, images):
            assert torch.equal(images, plate.model_plate)
            return torch.ones_like(template)

    latent = bind_reframe_latent(plate, inputs, FakeVAE())
    video, out_audio = nested_av_parts(latent)
    vm, am = latent["noise_mask"].unbind()
    assert video.eq(1).all() and torch.equal(audio, out_audio) and am.eq(1).all()
    assert vm.shape == (1,1,2,32,56) and vm.max() == 1 and vm.min() == 0
    result = torch.stack(list(iter_reframed_rgb(plate, torch.ones_like(plate.model_plate))))
    assert torch.equal(result[plate.alpha == 0], rough[plate.alpha == 0])
    assert result[0,249,402,1] == pytest.approx(25./255*.75+.25)
    assert result[0,250,420,1] == 1


@pytest.mark.parametrize("issue", ["fraction", "mask_shape", "fps", "all_empty"])
def test_malformed_or_empty_plates_do_not_silently_expand_edit(issue):
    rgb, hole, _, _ = plates()
    fps = 24
    if issue == "fraction":
        hole[0,100,100] = .5
    elif issue == "mask_shape":
        hole = hole[:1]
    elif issue == "fps":
        fps = 25
    elif issue == "all_empty":
        hole.zero_()
    with pytest.raises(ValueError):
        prepare_reframe_plate(rgb, hole, fps)


def test_real_lossless_master_and_unmodified_original_pcm(tmp_path, monkeypatch):
    rgb, hole, blend, protect = plates()
    plate = prepare_reframe_plate(rgb, hole, 24, blend, protect)
    decoded = torch.full_like(rgb, .8)
    length = 10000
    sound = torch.linspace(-.3, .3, length)
    audio = {"waveform": torch.stack((sound, -sound))[None], "sample_rate": 48000}
    frozen_pcm = audio["waveform"].clone()
    result, meta = write_reframe_delivery(plate, decoded, audio, tmp_path, "../master")
    assert result.parent == tmp_path.resolve()
    assert meta["untouched_source_exact"] and meta["preview"]["lossy"] and not meta["generated_audio_used"]
    assert meta["master"]["decoded_native_pcm"]["samples"] == length
    assert torch.equal(frozen_pcm, audio["waveform"])
    with av.open(str(Path(result)/"master.mkv")) as f:
        stream, = f.streams.video
        frames = list(f.decode(stream))
        assert len(frames) == 5 and (stream.width, stream.height) == (896,512)
        assert frames[-1].pts * frames[-1].time_base == Fraction(167,1000)
        picture = frames[0].to_ndarray(format="rgb24")
        assert np.array_equal(picture[plate.alpha[0].numpy()==0], np.full((int((plate.alpha[0]==0).sum()),3),25,np.uint8))
        assert np.array_equal(picture[plate.holes[0].numpy()], np.full((int(plate.holes[0].sum()),3),204,np.uint8))
    with av.open(str(Path(result)/"master.mkv")) as f:
        assert np.array_equal(np.concatenate([fr.to_ndarray().ravel() for fr in f.decode(audio=0)]),
                              frozen_pcm[0].T.contiguous().numpy().ravel())
    with av.open(str(Path(result)/"review.mp4")) as f:
        assert len(list(f.decode(video=0))) == 5
    # The name may be replaced between opens; RGB and PCM must share a single demuxer.
    opens = []
    original_open = av.open

    def counted_open(*args, **kwargs):
        opens.append(args[0])
        return original_open(*args, **kwargs)

    monkeypatch.setattr(av, "open", counted_open)
    exact, a, fps = decode_reframe_file(result/"master.mkv")
    assert len(opens) == 1
    assert fps == 24 and a["sample_rate"] == 48000 and torch.equal(a["waveform"], frozen_pcm)
    assert np.array_equal((exact[0] * 255).round().byte().numpy(), picture)


def test_bad_decoder_length_never_publishes(tmp_path):
    rgb, hole, _, _ = plates()
    plate = prepare_reframe_plate(rgb, hole, 24)
    with pytest.raises(ValueError, match="matching RGB"):
        list(iter_reframed_rgb(plate, rgb[:4]))
    assert not list(tmp_path.iterdir())


def _small_plate():
    rgb = torch.ones(5, 64, 64, 3)
    hole = torch.zeros(5, 64, 64)
    hole[:, 0, 0] = 1
    return rgb, hole


def test_source_ownership_survives_upstream_buffer_reuse():
    rgb, hole = _small_plate()
    plate = prepare_reframe_plate(rgb, hole, 24)
    rgb.zero_()
    restored = torch.stack(list(iter_reframed_rgb(plate, torch.zeros_like(rgb))))
    assert restored[~plate.holes].eq(1).all() and restored[plate.holes].eq(0).all()


def test_native_conditioning_is_not_a_writable_alias():
    rgb, hole = _small_plate()
    plate = prepare_reframe_plate(rgb, hole, 24)
    expected = plate.model_plate.clone()
    conditioning_inputs(plate, 64).zero_()
    assert torch.equal(plate.model_plate, expected)


@pytest.mark.parametrize("kind", ["hole", "preserve", "blend", "rgb", "imaginary"])
def test_check_source_precision_before_float32_conversion(kind):
    rgb, hole = _small_plate()
    precise = hole.double()
    precise[0, 0, 0] = 1 - 2**-30
    kwargs = {}
    if kind == "hole":
        hole = precise
    elif kind == "imaginary":
        hole = hole + 1j
    elif kind == "preserve":
        kwargs["preserve_mask"] = precise
    elif kind == "blend":
        kwargs["blend_alpha"] = hole.double() + 2**-30
    else:
        rgb = rgb.double() + 2**-30
    with pytest.raises(ValueError):
        prepare_reframe_plate(rgb, hole, 24, **kwargs)


def test_nonfloating_vae_latent_cannot_drive_diffusion():
    rgb, hole = _small_plate()
    plate = prepare_reframe_plate(rgb, hole.bool(), 24)
    inputs, _ = empty_av_latent(64, 64, 5)

    class IntegerVAE:
        def encode(self, images):
            return torch.ones_like(nested_av_parts(inputs)[0], dtype=torch.int32)

    with pytest.raises(ValueError, match="VAE latent"):
        bind_reframe_latent(plate, inputs, IntegerVAE())


@pytest.mark.parametrize("rate", [24, 48000])
def test_time_grid_rounds_to_nearest_tick_but_not_a_whole_tick(rate):
    from types import SimpleNamespace
    from h3_audio_t8_pkg.reframe_decode import _at_tick

    stamp = SimpleNamespace(pts=42, time_base=Fraction(1, 1000))
    assert _at_tick(stamp, Fraction(1, 24))
    assert _at_tick(stamp, Fraction(83, 2000))  # exact tie
    assert not _at_tick(SimpleNamespace(pts=1, time_base=Fraction(1, rate)), Fraction(0))
    assert not _at_tick(SimpleNamespace(pts=0, time_base=Fraction(0)), Fraction(0))
    assert not _at_tick(SimpleNamespace(pts=41, time_base=Fraction(1, 1000)), Fraction(1, 24))


def test_reframe_rejects_display_matrix_rotation(tmp_path):
    if not hasattr(av.video.stream.VideoStream, "set_display_rotation") or not hasattr(av.VideoFrame, "rotation"):
        pytest.skip("Writing and reading display matrices requires modern PyAV")
    path = tmp_path / "turned.mp4"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=24)
        stream.width, stream.height = 64, 32
        stream.set_display_rotation(90)
        for i in range(5):
            frame = av.VideoFrame.from_ndarray(np.full((32, 64, 3), i, np.uint8), format="rgb24")
            frame.pts = i
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
    with av.open(str(path), "r") as source:
        assert next(source.decode(video=0)).rotation % 360 != 0
    with pytest.raises(ValueError, match="orientation"):
        decode_reframe_file(path)
