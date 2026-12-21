"""CPU integration tests; the lift is a fixture, never evidence for a trained upscaler."""
import json

import pytest
import torch
from comfy_extras.nodes_custom_sampler import BasicGuider, DisableNoise, RandomNoise, SamplerCustomAdvanced

from h3_audio_t8_pkg.acceleration_recovery import stage_delivery, restore_delivery
from h3_audio_t8_pkg.h3_av_delivery import save_h3_av_safe
from h3_audio_t8_pkg.modular_sampling import progressive as stages, progressive_storage as storage
from h3_audio_t8_pkg.sampling import setup_dual_clock_sampling
from h3_audio_t8_pkg.two_pass_audio_continuation import continue_audio
from h3_audio_t8_pkg import h3_av_delivery
from test_h3_av_delivery import media
from test_modular_progressive_stages import inputs, low_only, restart, high_only
from test_native_latent_checkpoint_advanced import _latent
from test_progressive_sampling_runtime import stub_lifter, latent, conditioning
from test_two_pass_audio_continuation import model


def test_complete_av_restart_does_not_use_prompt_or_sampler(tmp_path):
    source = _latent()
    args = dict(video_sha="a"*64, audio_sha="b"*64)
    expected = stage_delivery(source, tmp_path, **args, recipe_sha="c"*64)
    restored, report = restore_delivery(tmp_path, expected, **args)
    assert report["sampler_calls"] == 0
    for key in ("samples", "noise_mask"):
        for a, b in zip(source[key].unbind(), restored[key].unbind()):
            assert torch.equal(a,b)
    with pytest.raises(ValueError):
        restore_delivery(tmp_path, expected, video_sha="x"*64, audio_sha=args["audio_sha"])
    with pytest.raises(ValueError):
        restore_delivery(tmp_path, "0"*64, **args)
    with pytest.raises(FileExistsError):
        stage_delivery(source, tmp_path, **args, recipe_sha="a"*64)


@pytest.mark.parametrize("failure", [OSError(28, "disk full"), KeyboardInterrupt()])
def test_failure_mid_stream_has_no_publication_and_can_restart(tmp_path, monkeypatch, failure):
    frames, audio = media()
    target = tmp_path/"retry.mp4"
    def fail(path, factory, **kwargs):
        assert next(iter(factory()))
        raise failure
    with monkeypatch.context() as local:
        local.setattr(h3_av_delivery.delivery, "_encode_rgb_frames_isolated", fail)
        with pytest.raises((OSError, RuntimeError, KeyboardInterrupt)):
            save_h3_av_safe(frames, audio, target)
    assert not list(tmp_path.iterdir())
    assert save_h3_av_safe(frames, audio, target)["status"] == "pass"


@pytest.mark.parametrize("low,high", [(4,4), (6,3)])
def test_high_retry_from_persisted_low_never_recomputes(tmp_path, low, high, stub_lifter, monkeypatch):
    case = inputs("t2va", low+high, low)
    boundary = low_only(case)
    rel, digest, _ = storage.save_boundary(boundary, tmp_path)
    original, _ = high_only(case, restart(case, boundary))
    def forbidden(*_a, **_kw):
        pytest.fail("recomputed LOW during HIGH replay")
    monkeypatch.setattr(stages, 'sample_low', forbidden)

    def interrupt(*args):
        raise InterruptedError("stop during HIGH")

    with pytest.raises(InterruptedError):
        high_only(case, restart(case, storage.load_boundary(tmp_path, rel, digest)[0]), callback=interrupt)
    final, info = high_only(case, restart(case, storage.load_boundary(tmp_path, rel, digest)[0]))
    assert json.loads(info)["execution"]["actual_apply_calls"] == high
    assert not json.loads(info)["low_executed"]
    for x,y in zip(original["samples"].unbind(), final["samples"].unbind()):
        assert torch.equal(x,y)


@pytest.mark.parametrize("low,high", [(4,4), (6,3)])
def test_equal_grid_split_keeps_both_streams(low, high):
    source = latent()
    selected, sampler, sigmas = setup_dual_clock_sampling(model(), source, low + high, 12., 3.)
    guider = BasicGuider.execute(selected, conditioning()).result[0]
    initial = RandomNoise.execute(87).result[0]
    def sample(start, noise, grid):
        return SamplerCustomAdvanced.execute(noise, guider, sampler, grid, start).result[0]
    expected = sample(source, initial, sigmas)
    coarse = sample(source, initial, sigmas[:low+1])
    next_input, noise, text = continue_audio(coarse, coarse, DisableNoise.execute().result[0],
                                              sigmas[:low+1], sigmas[low:], sampler)
    result = sample(next_input, noise, sigmas[low:])
    for a, b in zip(expected["samples"].unbind(), result["samples"].unbind()):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
    assert not json.loads(text)['initial_audio_fresh_noise']


def test_denoised_low_is_bound_to_recipe_and_not_a_delivery_restart(tmp_path):
    from h3_audio_t8_pkg.acceleration_recovery import save_low_for_upscale, load_low_for_upscale
    source = _latent()
    recipe = "e"*64
    digest = save_low_for_upscale(source,tmp_path,recipe)
    restored = load_low_for_upscale(tmp_path,digest,recipe)
    for field in ("samples", "noise_mask"):
        for a,b in zip(source[field].unbind(),restored[field].unbind()):
            assert torch.equal(a,b)
    with pytest.raises(ValueError, match="recipe"):
        load_low_for_upscale(tmp_path,digest,"f"*64)
    with pytest.raises(ValueError, match="descriptor"):
        load_low_for_upscale(tmp_path,"1"*64,recipe)
    with pytest.raises(FileExistsError):
        save_low_for_upscale(source,tmp_path,recipe)
    assert not (tmp_path / "delivery.json").exists()
    record = json.loads((tmp_path/"low-boundary.json").read_bytes())
    with (tmp_path/record["checkpoint"]).open("ab") as f:
        f.write(b"unexpected")
    with pytest.raises(ValueError):
        load_low_for_upscale(tmp_path,digest,recipe)


@pytest.mark.parametrize(("operation","codes","succeeds"), [
    ("strict AV decode", [3221225509, 0], True),
    ("strict video decode", [3221225509-2**32, 0], True),
    ("strict AV decode", [3221225509, 3221225509], False),
    ("strict AV decode", [3221225509, 1], False),
    ("AAC mux", [3221225509], False),
    ("strict AV decode", [1], False),
])
def test_strict_decode_retry_preserves_original_checks(operation, codes, succeeds, monkeypatch, tmp_path):
    from types import SimpleNamespace
    from h3_audio_t8_pkg import long_video_delivery as delivery
    calls = []
    def launch(args, **kw):
        value = codes[len(calls)]
        calls.append(tuple(args))
        return SimpleNamespace(returncode=value, poll=lambda: value)
    monkeypatch.setattr(delivery.subprocess, "Popen", launch)
    args = ["ffmpeg", "-xerror", "-threads", "1", "-i", "unpublished.mp4", "-f", "null", "-"]
    log = tmp_path / "decode.log"
    if succeeds:
        delivery._run_isolated_ffmpeg(args, log, operation)
    else:
        with pytest.raises(RuntimeError, match=f"exit code {codes[-1]} after {len(codes)} attempt"):
            delivery._run_isolated_ffmpeg(args, log, operation)
    assert calls == [tuple(args)] * len(codes)
    assert log.read_bytes().count(b"retry after transient") == len(calls)-1
