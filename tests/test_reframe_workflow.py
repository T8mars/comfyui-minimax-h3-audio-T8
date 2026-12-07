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


def test_real_lossless_master_and_unmodified_original_pcm(tmp_path):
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
    exact, a, fps = decode_reframe_file(result/"master.mkv")
    assert fps == 24 and a["sample_rate"] == 48000 and torch.equal(a["waveform"], frozen_pcm)
    assert np.array_equal((exact[0] * 255).round().byte().numpy(), picture)


def test_bad_decoder_length_never_publishes(tmp_path):
    rgb, hole, _, _ = plates()
    plate = prepare_reframe_plate(rgb, hole, 24)
    with pytest.raises(ValueError, match="matching RGB"):
        list(iter_reframed_rgb(plate, rgb[:4]))
    assert not list(tmp_path.iterdir())
