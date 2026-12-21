"""Controlled real Core forwards. Synthetic tiny weights, not trained video."""
import json
import sys

import pytest
import torch
import comfy.nested_tensor
from comfy.ldm.minimax import model as core
from h3_audio_t8_pkg.acceleration_campaign import make_schedule, observed_routes
from h3_audio_t8_pkg.acceleration_evidence import CallEvidence
from h3_audio_t8_pkg.h3_memory_advanced import configure_chunk_feed_forward, configure_low_vram_attention
from h3_audio_t8_pkg.pika_two_pass import sample_pika_two_pass
from h3_audio_t8_pkg.sampling import setup_dual_clock_sampling
from test_fast_h3_v2_core_sampler import model, sample
from test_progressive_sampling_runtime import conditioning, latent, stub_lifter


@pytest.mark.skipif(not hasattr(sys, "monitoring") or not hasattr(core, "MLP_CHUNK_TOKENS"),
                    reason="Require Core with split MLP and CPython monitoring")
def test_split_heads_can_also_change_ffn_dispatch(monkeypatch):
    # Move the native split boundary for this tiny fixture instead of computing 8k-token attention.
    monkeypatch.setattr(core, "MLP_CHUNK_TOKENS", 256)
    source = latent()
    source["samples"] = comfy.nested_tensor.NestedTensor((
        torch.zeros(1,24,2,24,32),source["samples"].unbind()[1]))
    results = {}
    for arm, state, row in make_schedule("native,h1,h2,h1f2,h2f2",1):
        if state != "cold":
            continue
        selected, sampler, sigmas = setup_dual_clock_sampling(model(),source,2,12.,3.)
        if row["heads"] > 1 or row["memory_forward"]:
            selected = configure_low_vram_attention(selected,row["heads"])[0]
        if row["ffn"] > 1:
            selected = configure_chunk_feed_forward(selected,row["ffn"],256)[0]
        block = selected.get_model_object("diffusion_model").blocks[0]
        trace = CallEvidence()
        for name,layer in [("ffn.fc1.0",block.mlp.fc1),("qkv.0",block.attn.qkv_proj)]:
            trace.watch(layer.forward,name,owner=layer,event="return")
        with trace.capture():
            result = sample(selected,sampler,sigmas,source)[0]["samples"].unbind()
        route = observed_routes({"python_returns":trace.counts})
        assert route["projections_per_layer_histogram"] == {2:1}
        assert route["ffn_projections"] == (4 if arm in ("native","h1f2","h2f2") else 2)
        results[arm] = result
    for streams in results.values():
        for reference,actual in zip(results["native"],streams):
            torch.testing.assert_close(actual,reference,atol=1e-5,rtol=1e-5)


@pytest.mark.parametrize("split",[2,4])
def test_lcm_target_keyframes_match_both_canvases_without_resizing_reference(split,stub_lifter):
    high = latent()
    low = {"samples":comfy.nested_tensor.NestedTensor((torch.zeros(1,24,2,2,4),high["samples"].unbind()[1]))}
    a,b = conditioning(),conditioning()
    for pos,h,w in ((a,2,4),(b,4,8)):
        edges = torch.eye(h,w).reshape(1,1,1,h,w).repeat(1,24,1,1,1)
        pos[0][1].update(minimax_frame_count=5,minimax_keyframes=[
            {"resolved_frame_index":i,"latent":edges.roll(i//4,dims=-1)} for i in (0,4)])
    selected = model()
    result, clean, raw = sample_pika_two_pass(selected,a,low,b,high,"cpu-test-double",787,split)
    info = json.loads(raw)
    assert info["completed_apply_model_calls"] == {"low":split, "high":6-split}
    assert info["fresh_noise_draws"] == 5 and info["high_evaluations"] >= 2
    assert len(stub_lifter) == 1 and info["upscaler"]["test_double"]
    for pos, output in ((a,clean),(b,result)):
        video,audio = output["samples"].unbind()
        assert all(k["latent"].shape[-2:]==video.shape[-2:] for k in pos[0][1]["minimax_keyframes"])
        assert torch.isfinite(video).all() and torch.isfinite(audio).all()
        assert audio.shape == high["samples"].unbind()[1].shape
