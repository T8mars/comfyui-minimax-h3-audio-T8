"""Loop output ownership, request audit, and low-precision SFX regressions."""
from types import SimpleNamespace
import json

import pytest
import torch
from comfy.ldm.minimax import model as native
from comfy.ldm.modules import attention

from h3_audio_t8_pkg.av_loop_clock import LoopPlan
from h3_audio_t8_pkg.av_loop_runtime import KEY, audit_loop, configure_loop, decode_loop
from h3_audio_t8_pkg.core import empty_av_latent
from h3_audio_t8_pkg.local_sfx import prepare_local_sfx_candidates
from test_fast_h3_v2_core_sampler import model
from test_h24_av_loop_core import sample


def _sound(wave, rate=32000):
    return {"waveform": wave.reshape(1, 1, -1), "sample_rate": rate}


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_sfx_resamples_before_final_cast_and_leaves_stems_untouched(dtype):
    source = _sound(torch.full((4410,), .02, dtype=dtype), 44100)
    candidate = _sound((.1 * torch.sin(torch.arange(1600) * .017)).to(dtype))
    original = source["waveform"].clone()
    kwargs = dict(start_seconds=.01, end_seconds=.04, candidate_start_seconds=.01,
                  selection="external", fade_seconds=.003, level_policy="target_rms_ceiling",
                  target_rms_dbfs=-6, headroom_policy="attenuate_candidate")
    actual = prepare_local_sfx_candidates(source, candidate, protected_voice_audio=source, **kwargs)
    fp_source = _sound(original.float(), 44100)
    expected = prepare_local_sfx_candidates(fp_source, _sound(candidate["waveform"].float()),
                                            protected_voice_audio=fp_source, **kwargs)
    wave = actual[0]["waveform"]
    assert torch.equal(original, source["waveform"])
    assert wave.dtype == dtype and torch.equal(wave[..., :441], original[..., :441])
    assert torch.equal(wave[..., 1764:], original[..., 1764:])
    torch.testing.assert_close(wave, expected[0]["waveform"].to(dtype), rtol=0, atol=0)
    assert json.loads(actual[3])["candidates"]["external"]["resampled"]


def test_quiet_real_candidate_is_not_classed_as_silence_before_gain():
    source = _sound(torch.full((640,), .03125, dtype=torch.float16))
    candidate = _sound(torch.full((640,), 1.e-8))
    selected, _, _, report = prepare_local_sfx_candidates(source, candidate, 0, .02,
        selection="external", fade_seconds=0, level_policy="target_rms", target_rms_dbfs=-20)
    assert json.loads(report)["candidates"]["external"]["input_window_rms"] > 0
    assert torch.equal(selected["waveform"], torch.full_like(source["waveform"], .1))


@pytest.mark.parametrize("rate", [float("inf"), float("nan"), True, 32000.5])
def test_sfx_rate_error_names_the_bad_input(rate):
    source = _sound(torch.ones(1000))
    with pytest.raises(ValueError, match="external.*sample rate"):
        prepare_local_sfx_candidates(source, _sound(torch.ones(1000), rate), 0, .02)


def _decode(pixels, pad=2):
    plan = LoopPlan(22, pad_clips=pad)
    va = SimpleNamespace(decode=lambda _: pixels)
    pcm = torch.zeros(1, (plan.audio_ticks + 2*plan.audio_pad)*800, 2)
    aa = SimpleNamespace(decode=lambda _: pcm, audio_sample_rate=32000)
    frames, sound, _ = decode_loop(empty_av_latent(32, 32, plan.length)[0], va, aa, plan)
    return frames, sound["waveform"], pcm


def test_decode_owns_only_the_cropped_buffers_even_for_more_padding_than_content():
    pixels = torch.full((1, 90, 32, 32, 3), .25)
    frames, sound, pcm = _decode(pixels)
    assert frames.shape == (17, 32, 32, 3) and sound.shape == (1, 2, 22667)
    assert frames.untyped_storage().nbytes() == frames.numel()*frames.element_size()
    assert sound.untyped_storage().nbytes() == sound.numel()*sound.element_size()
    pixels.fill_(1.)
    pcm.fill_(.125)
    assert (frames == .25).all() and (sound == 0).all()


@pytest.mark.parametrize("height,width,dtype", [
    (0, 32, torch.float32), (32, 0, torch.float32), (32, 32, torch.uint8),
])
def test_periodic_decode_will_not_emit_empty_or_integer_images(height, width, dtype):
    with pytest.raises(ValueError, match="video decoder"):
        _decode(torch.zeros(90, height, width, 3, dtype=dtype))


@torch.no_grad()
def test_failed_periodic_preflight_supersedes_previous_success(monkeypatch):
    monkeypatch.setattr(native, "optimized_attention", attention.attention_pytorch)
    plan = LoopPlan(22)
    selected, _ = configure_loop(model(), plan)
    sample(selected, plan, steps=1)
    assert audit_loop(selected)["last_request"]["forward_calls"] == 1
    owner = selected.get_attachment(KEY)
    with pytest.raises(ValueError, match="latent_shapes"):
        owner.sampler(None, SimpleNamespace(inner_model=SimpleNamespace()), None, {}, None, None)
    report = audit_loop(selected)
    assert not report["request_active"]
    assert report["last_request"]["status"] == "failed"
    assert "latent_shapes" in report["last_request"]["error"]
    assert report["last_request"]["forward_calls"] == report["last_request"]["view_calls"] == 0
    sample(selected, plan, steps=1)
    assert audit_loop(selected)["last_request"]["forward_calls"] == 1
    assert not torch.cuda.is_initialized()
