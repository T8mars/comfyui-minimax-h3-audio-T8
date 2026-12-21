"""Do not reuse a different row's QKV. Exercise actual INT8 dynamic LoRA on CPU."""
from collections import Counter
import sys
from types import SimpleNamespace

import pytest
import torch

from comfy.weight_adapter.lora import LoRAAdapter
from h3_audio_t8_pkg.acceleration_evidence import CallEvidence
from h3_audio_t8_pkg.acceleration_producer import _cast_for_one_attention, sparse_producer_session
from test_t21_one_cast import create


@pytest.mark.skipif(not hasattr(sys, "monitoring"), reason="3.12 monitoring")
@pytest.mark.parametrize("count", [1,2,5])
@torch.inference_mode()
def test_one_dynamic_cast_different_rows_exact_and_failure_safe(count,tmp_path):
    layer, _ = create(tmp_path,count)
    x = torch.randn(19,32,dtype=torch.bfloat16)
    def split():
        trace = CallEvidence()
        trace.watch(LoRAAdapter.calculate_weight, "lora", event="return")
        with trace.capture():
            result = torch.cat([layer(chunk) for chunk in x.split(8)])
        return result, trace.counts["lora"]
    baseline, calls = split()
    assert calls == count*3
    counts = Counter()
    with _cast_for_one_attention(layer, counts):
        y, calls = split()
        assert torch.equal(y,baseline)
        assert calls == count
    assert counts["reused_casts"] == 2 and counts["producer_casts"] == 1
    assert "forward_comfy_cast_weights" not in vars(layer)
    with pytest.raises(KeyboardInterrupt), _cast_for_one_attention(layer, counts):
        layer(x[:1])
        raise KeyboardInterrupt()
    assert "forward_comfy_cast_weights" not in vars(layer)
    assert split()[1] == count*3 and counts["producer_casts"] == 2


@torch.inference_mode()
def test_real_core_patch_identity_scoped_during_injected_attention(monkeypatch,tmp_path):
    from comfy_extras import nodes_sparse_attention as sparse
    layer, model = create(tmp_path,2)
    class Block(torch.nn.Module):
        def forward(self, x, attention=None):
            return attention(x)
    block = Block()
    block.attn = SimpleNamespace(qkv_proj=layer)
    model.net.blocks=[block]
    x = torch.randn(11,32,dtype=torch.bfloat16)
    def chunked(attn, data, *args):
        return torch.cat([attn.qkv_proj(z) for z in data.split(5)])
    patch = sparse.make_h3_block_patch(block,0,object())
    monkeypatch.setattr(sparse, "h3_eligible", lambda *_:True)
    monkeypatch.setattr(sparse, "h3_sparse_attention", chunked)
    def call():
        return patch({"img":x, "rope_freqs":None, "transformer_options":{}},
                     {"original_block":lambda a:block(x,attention=a["attention"])})
    ref = call()
    with sparse_producer_session(model) as counts:
        for _ in range(2):
            assert torch.equal(ref,call())
            assert "forward_comfy_cast_weights" not in vars(layer)
        assert block(x,attention=lambda z:z) is x
    assert not block._forward_pre_hooks
    assert counts["producer_casts"]==2 and counts["reused_casts"]==4
    assert counts["dense_or_foreign"]==1


@torch.inference_mode()
def test_no_lora_preserves_fused_quantized_module(tmp_path):
    layer,_ = create(tmp_path,0)
    counts=Counter()
    with _cast_for_one_attention(layer,counts):
        assert 'forward_comfy_cast_weights' not in vars(layer)
    assert counts=={"pass:no_dynamic_patch":1}
