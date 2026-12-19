"""Trusted media boundary regressions: run with CPU, no models or GUI."""
from __future__ import annotations

import json
import math
import shutil

import pytest
import torch

from h3_audio_t8_pkg import audio_ops
from h3_audio_t8_pkg.audio_integrity_advanced import (
    analyze_audio_integrity,
    analyze_audio_perceptual_drift,
)
from h3_audio_t8_pkg.audio_opening_fade import mute_fade_audio
from h3_audio_t8_pkg.h3_av_delivery import _prepare_audio, save_h3_av_safe


def _pcm(rate=32000, dtype=torch.float32, samples=32000):
    t = torch.arange(samples) / 32000
    return dict(sample_rate=rate, waveform=(.1 * torch.sin(505 * t)).to(dtype).view(1, 1, -1))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_precision_pcm_resample_and_duck_matches_float(dtype):
    source = _pcm(dtype=dtype, samples=1600)
    source["waveform"] = source["waveform"][..., ::2]
    before = source["waveform"].clone()
    generated = _pcm(44100, dtype, samples=1103)
    result = audio_ops.mix_audio(source, generated, output_sample_rate="generated")
    expected = audio_ops.mix_audio(
        {**source, "waveform": source["waveform"].float()},
        {**generated, "waveform": generated["waveform"].float()},
        output_sample_rate="generated",
    )
    assert result["sample_rate"] == 44100
    torch.testing.assert_close(result["waveform"].float(), expected["waveform"], atol=0.001, rtol=0.001)
    assert torch.equal(source["waveform"], before)


@pytest.mark.parametrize("rate", [0, -1, True, 44100.5])
def test_mix_trim_and_audits_do_not_silently_truncate_or_divide_by_invalid_rate(rate):
    sound = _pcm(rate, samples=50)
    for func, args in [
        (audio_ops.mix_audio, (sound, sound)),
        (audio_ops.trim_av_output, (torch.zeros(24, 2, 2, 3), 0, 1, sound)),
        (analyze_audio_integrity, (sound,)),
        (analyze_audio_perceptual_drift, (sound, sound)),
    ]:
        with pytest.raises(ValueError, match="sample.rate|sample rate"):
            func(*args)


@pytest.mark.parametrize("field", ["source_gain_db", "generated_gain_db", "duck_generated", "peak_limit_dbfs"])
def test_mixer_rejects_nonfinite_controls_and_pcm(field):
    sound = _pcm(samples=80)
    with pytest.raises(ValueError, match="finite"):
        audio_ops.mix_audio(sound, sound, **{field: math.nan})
    other = _pcm(samples=80)
    other["waveform"][0, 0, 0] = math.inf
    with pytest.raises(ValueError, match="finite"):
        audio_ops.mix_audio(sound, other)


def _bad_constant(name):
    pytest.fail(f"Invalid non-JSON number: {name}")


@pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan])
def test_audits_abstain_and_return_strict_json_and_finite_scalar_outputs_for_bad_pcm(bad):
    ref = _pcm()
    audio = _pcm()
    audio["waveform"][..., 250:500] = bad
    for result in (analyze_audio_integrity(audio), analyze_audio_perceptual_drift(ref, audio)):
        assert result[0] is audio
        assert result[1:3] == (False, "ABSTAIN")
        report = json.loads(result[-1], parse_constant=_bad_constant)
        assert "nonfinite_samples" in {it["code"] for it in report["findings"]}
        assert all(math.isfinite(x) for x in result[3:-1])
    assert not torch.isfinite(audio["waveform"][..., 250:500]).any()


def test_nan_tolerance_cannot_mask_duration_mismatch():
    with pytest.raises(ValueError, match="finite"):
        analyze_audio_integrity(_pcm(), video_frame_count=48, max_av_delta_ms=math.nan)
    with pytest.raises(ValueError, match="finite"):
        analyze_audio_perceptual_drift(_pcm(), _pcm(samples=26000), max_duration_delta_ms=math.nan)


@pytest.mark.parametrize("mode", ["absolute_endpoints", "legacy_duration"])
def test_subsample_trim_is_not_a_valid_empty_audio(mode):
    with pytest.raises(ValueError, match="sample"):
        audio_ops.trim_av_output(torch.zeros(1, 2, 2, 3), 0., 1e-7, _pcm(), audio_boundary_policy=mode)


def test_empty_audio_is_not_pad_to_silence_but_an_explicit_silent_track_is_valid():
    with pytest.raises(ValueError, match="empty|sample"):
        _prepare_audio(_pcm(samples=0), 24, 24, False)
    values, _, _, _, expected = _prepare_audio(_pcm(samples=1), 24, 24, False)
    assert expected == values.shape[-1] == 32000
    assert not values.any()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg required")
@pytest.mark.parametrize("rate", [32000, 44100, 48000])
def test_mute_trim_save_keeps_rational_end_and_nonzero_origin(tmp_path, rate):
    frames = torch.rand(8, 32, 32, 3)
    source = _pcm(rate, samples=rate)
    clip, sound, trace = audio_ops.trim_av_output(
        frames, 1 + 1/24, 3/24, source, source_time_origin_seconds=1, audio_boundary_policy="absolute_endpoints")
    muted, fade = mute_fade_audio(sound, True, 1, 5, "24")
    assert json.loads(fade)["mute_samples"] == math.ceil(rate / 24)
    assert torch.count_nonzero(muted["waveform"][..., :math.ceil(rate / 24)]) == 0
    logical = round(rate * 4 / 24) - round(rate / 24)
    assert json.loads(trace)["audio_mapping"]["output_samples"] == logical
    report = save_h3_av_safe(clip, muted, tmp_path / "sync.mp4", preserve_audio_length=True)
    assert report["delivery_verification"]["logical_audio_samples"] == logical
    assert report["delivery_verification"]["full_decode_verified"] is True
