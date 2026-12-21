"""Probe real Core LoRA order and QKV count, not trained or runtime-branch throughput."""
import sys

import pytest
import torch
import comfy.sd
from comfy_extras.nodes_custom_sampler import BasicGuider, RandomNoise, SamplerCustomAdvanced
from h3_audio_t8_pkg.acceleration_evidence import CallEvidence
from h3_audio_t8_pkg.h3_memory_advanced import configure_low_vram_attention
from h3_audio_t8_pkg.sampling import setup_dual_clock_sampling
from test_fast_h3_v2_core_sampler import model
from test_progressive_sampling_runtime import conditioning, latent


KEY = "diffusion_model.blocks.0.attn.qkv_proj"


def trial(stack, heads):
    patcher = model()
    qkv = patcher.get_model_object(KEY)
    out, inner = qkv.weight.shape
    for rank, strength in stack:
        rng = torch.Generator().manual_seed(500+rank)
        weights = {KEY+".lora_up.weight":torch.randn(out, rank,generator=rng)*.02,
                   KEY+".lora_down.weight":torch.randn(rank,inner,generator=rng)*.02}
        patcher,_ = comfy.sd.load_lora_for_models(patcher, None, weights, strength, 0.)
    source = latent()
    prepared, sampler, sigmas = setup_dual_clock_sampling(patcher, source, 2, 12., 3.)
    if heads > 1:
        prepared = configure_low_vram_attention(prepared, heads)[0]
    attachments = prepared.patches.get(KEY + ".weight", [])
    assert [item[0] for item in attachments] == [value for _,value in stack]
    guider = BasicGuider.execute(prepared, conditioning()).result[0]
    trace = CallEvidence()
    trace.watch(qkv.forward, 'qkv', owner=qkv, event='return')
    with trace.capture():
        result = SamplerCustomAdvanced.execute(RandomNoise.execute(89).result[0], guider, sampler, sigmas, source)
    assert trace.counts['qkv'] == 2
    return result.result[0]["samples"].unbind()


@pytest.mark.skipif(not hasattr(sys, 'monitoring'), reason="3.12+ trace API")
@pytest.mark.parametrize("count", [0,1,2,4,5])
@pytest.mark.parametrize("reverse", [False,True])
def test_model_only_projection_once_per_step(count, reverse):
    stack = [(1,.5),(3,-.7),(4,1.2),(6,-.1),(8,.63)][:count]
    if reverse:
        stack.reverse()
    expected = trial(stack, 1)
    result = trial(stack, 3)
    for a,b in zip(expected, result):
        torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-5)
