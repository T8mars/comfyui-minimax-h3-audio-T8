"""Tiny Core plumbing only. No trained media or GPU claim."""
import copy
import json
from pathlib import Path
import runpy

import pytest
import torch
from comfy_extras.nodes_custom_sampler import BasicGuider, RandomNoise, SamplerCustomAdvanced

from h3_audio_t8_pkg import speed_advanced as speed
from h3_audio_t8_pkg.acceleration_forecast import forecast
from h3_audio_t8_pkg.acceleration_residency import observe_placement
from h3_audio_t8_pkg.sampling import setup_dual_clock_sampling
from test_fast_h3_v2_core_sampler import model
from test_progressive_sampling_runtime import conditioning, latent


@pytest.mark.parametrize('n', [8, 20, 25])
def test_real_core_gate_plumbing(n):
    source = latent()
    positive = conditioning()
    initial, sampler, sigmas = setup_dual_clock_sampling(model(), source, n, 12., 3.)
    with forecast(initial, positive, sigmas, sampler="dual_clock_euler") as (prepared, session):
        guider = BasicGuider.execute(prepared, positive).result[0]
        noise = RandomNoise.execute(15).result[0]
        with observe_placement(prepared) as stats:
            result = SamplerCustomAdvanced.execute(noise, guider, sampler, sigmas, source).result[0]
    assert len(stats["placements"]) == 1
    assert all(torch.isfinite(x).all() for x in result["samples"].unbind())
    assert not session.history
    if n == 8:
        assert session.reason == "short_schedule" and prepared is initial
    else:
        assert not session.reason, session.report()
        assert session.full + session.predictions == n
        assert session.predictions > 0, session.report()
        assert "diffusion_model._run_blocks" not in initial.object_patches


@pytest.mark.parametrize("policy", ["fixed", "dense", "online"])
def test_real_core_changed_grids_keep_av_time_and_nfe(monkeypatch, policy):
    plan,_ = speed.build_speed_plan(width=256, height=128, steps=8, scales=".5,1",
        transition_mode="manual_sigmas",manual_transition_sigmas=".95",delta=.01,
        shift_video=12.,transform="dct",profile_policy="require_validated_profile",fallback_policy="error")
    original = copy.deepcopy(plan)
    source = dict(schema=speed.SPEED_SOURCE_SCHEMA, audio_mode='native', length=5,
                  resolved_task='ref2va', ref_images={'ref_image_0':torch.ones(1,32,64,3)})
    def build(src,width,height):
        av,_ = speed.empty_av_latent(width,height,src["length"])
        positive = conditioning()
        positive[0][1]["minimax_refs"] = [
            dict(kind='image',latent=torch.ones(1,24,1,8,16),latent_h=8,latent_w=16)]
        return speed.StageConditioning(positive, av, None, 'test', '{}', 'stub_encoder')
    monkeypatch.setattr(speed, "_build_stage", build)
    result, *_, raw = speed.execute_speed_sampling(model(), plan, source, shift_audio=3.,
        seed=5,execution_scope="multimodal_research_exp",dct_chunk_size=16,
        reduce_dense_references=policy=="dense", adaptive_threshold=10. if policy=="online" else None,
        measure_stages=True)
    report = json.loads(raw)
    assert plan == original and report["nfe"] == 8
    first,last = report["stages"]
    assert first['audio_shape'] == last['audio_shape']
    assert all(torch.isfinite(t).all() for t in result['samples'].unbind())
    assert first["sampling_seconds"] > 0 and first["dct_seconds"] > 0
    if policy == "online":
        assert first["online_switch"]["delayed"] and first["nfe"] == plan["segments"][0]["nfe"] + 1
    if policy == "dense":
        assert first["reference_reduction"]["reason"] == "reduced"
        assert last["reference_reduction"]["reason"] == "full_grid"
        assert first["packed_cost"]["segments"]["ref_img"] < last["packed_cost"]["segments"]["ref_img"]
    compare = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/compare_h3_native.py"))
    case = dict(workload=dict(width=256, height=128, nfe=8, frames=5),
                experiment=dict(speed_policy=policy, speed=report, decoded_frames=5,
                                python_returns={"dit":8}, requested_attention="core-default"))
    final = dict(zip(("video", "audio"), result["samples"].unbind()))
    stats = compare["speed_summary"](case, final)
    assert not stats["observations"] and stats["packed_rows_times_nfe"] > 0
    case["experiment"]["requested_attention"] = "core-spark"
    assert compare["speed_summary"](case, final)["observations"] == ["sparse_zero_hits"]
    if policy == "dense":
        wrong = copy.deepcopy(case)
        wrong["experiment"]["speed"]["stages"][0]["reference_reduction"]["before"] += 1
        with pytest.raises(ValueError, match="restoration"):
            compare["speed_summary"](wrong, final)
    with pytest.raises(ValueError, match="timeline"):
        compare["speed_summary"](case, dict(final, audio=torch.zeros(5)))
    case["experiment"]["python_returns"]["dit"] = 7
    with pytest.raises(ValueError, match="evaluations"):
        compare["speed_summary"](case, final)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_online_resume_aligns_each_target_with_the_returned_state(device):
    from comfy.nested_tensor import NestedTensor
    original = NestedTensor((torch.ones(1, 2, 3, 4, 6), torch.zeros(1, 2, 5)))
    state = NestedTensor((torch.ones(1, 2, 3, 4, 6, device=device, dtype=torch.float16),
                          torch.ones(1, 2, 5, device=device, dtype=torch.float64)))
    target = speed._continuation_target(original, state)
    noise = speed.solve_segment_noise(state, target, sigma=.5, audio_scale=2., noise_scale=1.)
    for old, ref, actual in zip(original.unbind(), state.unbind(), noise.unbind()):
        assert old.device.type == "cpu" and old.dtype == torch.float32
        assert (actual.shape, actual.device, actual.dtype) == (ref.shape, ref.device, ref.dtype)
    if device == "cpu":
        assert torch.all(noise.unbind()[0] == 1.) and torch.all(noise.unbind()[1] == 2.)
