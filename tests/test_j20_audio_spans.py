import json

import pytest
import torch
import comfy.utils
from comfy_extras.nodes_custom_sampler import BasicGuider, RandomNoise, SamplerCustomAdvanced

from h3_audio_t8_pkg.audio_spans import deliver, prepare, stereo
from h3_audio_t8_pkg.sampling import setup_dual_clock_sampling, time_shift_sigma
from h3_audio_t8_pkg.nodes_audio_spans import MiniMaxH3SpanMasterT8
from test_dialogue_audio import FakeAudioVAE, make_audio, make_av_latent
from test_fast_h3_v2_core_sampler import model
from test_progressive_sampling_runtime import latent, conditioning


def test_center_dialogue_does_not_disappear_or_overload():
    track = make_audio(1)
    assert stereo(track, "mono_or_stereo")[0] is track
    track["waveform"] = torch.zeros(1, 6, 32000)
    track["waveform"][:, 2] = torch.linspace(-1., 1., 32000)
    with pytest.raises(ValueError, match="布局"):
        stereo(track, "mono_or_stereo")
    mixed, report = stereo(track, "5.1")
    assert mixed["waveform"].shape == (1, 2, 32000)
    assert torch.equal(*mixed["waveform"].unbind(1))
    assert .25 < mixed["waveform"].amax() < .35
    assert report["channels"][2] == "FC"
    track["waveform"].fill_(1.)
    assert stereo(track, "5.1(side)")[0]["waveform"].abs().max() <= 1


def test_absolute_quantization_prior_cap_and_empty():
    av = make_av_latent(120)
    video, audio = av["samples"].unbind()
    mask = av["noise_mask"].unbind()[1]
    mask[..., 2] = 0
    vae = FakeAudioVAE()
    src = make_audio(5)
    out = prepare(None, av, src, vae, "[]")[1]
    assert av is out and not vae.encode_calls
    assert prepare(None, av, src, vae, "[[0,1]]", 1.)[1] is av
    _, out, report = prepare(None, av, src, vae, "[[3,5],[0.5,1.201],[1.1,2]]", 1.)
    assert report["local_rows"] == [[0,40],[80,120]]
    assert report["absolute_seconds"] == [[1.,2.],[3.,4.]]
    assert report["source_offset_samples"] == 32000
    assert out["samples"].unbind()[0] is video
    updated = out["samples"].unbind()[1]
    assert torch.equal(updated[..., 2], audio[..., 2])
    assert torch.equal(updated[..., 40:80], audio[..., 40:80])
    assert (updated[..., :2] == .25).all()
    assert (out["noise_mask"].unbind()[1][..., 40:80] == .5).all()
    assert not out["noise_mask"].unbind()[1][..., 80:].count_nonzero()
    _, guided, info = prepare(None, av, src, vae, "[[0.001,0.0501]]", mode="guide_only", guide_denoise=.4)
    assert info["local_rows"] == [[1,3]]
    assert torch.all(guided["noise_mask"].unbind()[1][...,1] == .4)
    assert (mask[...,1] == .5).all()
    with pytest.raises(ValueError, match="超出原音"):
        prepare(None, av, src, vae, "[[5,6]]", 4.)


@pytest.mark.parametrize("bad", ["[[0,0]]","[[0,-1]]","[0]","[[false,2]]","[[NaN,3]]","{}"])
def test_invalid_spans(bad):
    with pytest.raises(ValueError):
        prepare(None, latent(), None, None, bad)


@pytest.mark.parametrize("mode", ["lock_clean","lock_noised_experimental"])
def test_actual_core_dual_loop(mode):
    av = latent()
    original, sampler, sigmas = setup_dual_clock_sampling(model(), av, 4, 12., 3.)
    m, out, _ = prepare(original, av, make_audio(.2), FakeAudioVAE(), "[[0,0.05],[0.15,0.2]]", mode=mode)
    assert "scale_latent_inpaint" not in original.object_patches
    observed = []
    prior = m.get_model_object("scale_latent_inpaint")
    def capture(**kw):
        result = prior(**kw)
        shapes = m.model.latent_shapes
        y = comfy.utils.unpack_latents(result, shapes)[1]
        noise = comfy.utils.unpack_latents(kw["noise"], shapes)[1]
        source = comfy.utils.unpack_latents(kw["latent_image"], shapes)[1]
        z = time_shift_sigma(kw["sigma"],12.,3.) if mode == "lock_noised_experimental" else 0.
        torch.testing.assert_close(y[..., :2], (noise*z+source*(1-z))[..., :2])
        observed.append(noise.clone())
        return result
    m = m.clone()
    m.add_object_patch("scale_latent_inpaint",capture)
    guider = BasicGuider.execute(m, conditioning()).result[0]
    result = SamplerCustomAdvanced.execute(RandomNoise.execute(412).result[0], guider, sampler, sigmas, out).result[0]
    assert len(observed)==4 and all(torch.equal(x,observed[0]) for x in observed)
    y = result["samples"].unbind()[1]
    for part in (y[..., :2], y[..., 6:]):
        torch.testing.assert_close(part, torch.full_like(part, .25), rtol=0, atol=1e-6)
    assert y[...,2:6].abs().max() > .01


def test_pcm_center_replaced_music_absolute_even_on_cut_inside_fade():
    sr = 32000
    master = make_audio(3)
    master["waveform"] = torch.rand((1,2,sr*3),generator=torch.Generator().manual_seed(17))*.1
    music = make_audio(3)
    music["waveform"] = master["waveform"]*.35
    kwargs = dict(source_audio=master, spans_json="[[0,0.997],[2.003,3]]", music=music,
                  music_start_seconds=.125, music_stop_seconds=1.75, music_gain=.3, fade_ms=10.)
    full, info = deliver(make_audio(3,value=.01), **kwargs)
    parts = [deliver(make_audio(1,value=.01),shot_start_seconds=k, **kwargs)[0]["waveform"] for k in range(3)]
    y = full["waveform"]
    assert torch.equal(y, torch.cat(parts,dim=-1))
    assert info["exact_samples"] == 63808
    for a,b in info["local_pcm_intervals"]:
        assert torch.equal(y[...,a:b],master["waveform"][...,a:b])
    assert (y[...,40000] > .01).all()
    assert (y[...,60000] == .01).all()
    output = MiniMaxH3SpanMasterT8.execute(generated=make_audio(3,value=.01),**kwargs)
    assert torch.equal(y,output.result[0]["waveform"])
    assert json.loads(output.result[1])["scope"]=="PCM_before_codec"
    assert deliver(full, "[]")[0] is full
    with pytest.raises(ValueError,match="同采样率"):
        deliver(full,"[[0,1]]",source_audio=make_audio(3,sample_rate=44100))
