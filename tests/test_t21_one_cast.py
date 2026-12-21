"""Tiny real INT8 + Core LoRA; compare actual casts and exact CPU output."""
from types import SimpleNamespace
import sys

import pytest
import torch

from comfy import ops
from comfy.model_patcher import LowVramPatch
from comfy.patcher_extension import CallbacksMP
from comfy.weight_adapter.lora import LoRAAdapter
from h3_audio_t8_pkg.acceleration_evidence import CallEvidence
from h3_audio_t8_pkg.acceleration_one_cast import _eligibility, one_cast_session
from test_h21_quant_execution import int8_module
from test_t21_placement import Patcher


def create(tmp_path, count):
    module, _ = int8_module(tmp_path, bias=False)
    layer = module.control
    model = Patcher()
    model.net.blocks = [SimpleNamespace(mlp=SimpleNamespace(fc2=layer))]
    g = torch.Generator().manual_seed(52)
    table = {"x":[]}
    for i in range(count):
        rank = 2+i
        up = torch.randn(32,rank,generator=g)
        down = torch.randn(rank,32,generator=g)
        adapter = LoRAAdapter(set(), (up,down,float(rank),None,None,None))
        table["x"].append((.05*(-1)**i,adapter,1.,None,None))
    layer.weight_function = [LowVramPatch("x",table)] if count else []
    return layer, model


def dispatch(model, event):
    for (kind, _), fn in model.callbacks.items():
        if kind == event:
            fn(model)


@pytest.mark.skipif(not hasattr(sys, "monitoring"), reason="3.12 trace")
@pytest.mark.parametrize("patches", [1,2,5])
@pytest.mark.parametrize("rows", [1,7,33])
@torch.inference_mode()
def test_one_cast_unchanged_even_for_negative_strength(tmp_path, patches, rows):
    layer, model = create(tmp_path, patches)
    saved = layer.weight._qdata.clone()
    x = torch.randn(rows,64,dtype=torch.bfloat16)
    def run():
        trace = CallEvidence()
        trace.watch(LoRAAdapter.calculate_weight, "lora", event="return")
        with trace.capture():
            y = ops.linear_input_act(layer,x,"swiglu")
        return y, trace.counts["lora"]
    original, before = run()
    owned = "comfy_force_forward" in vars(layer)
    with one_cast_session(model) as report:
        dispatch(model, CallbacksMP.ON_PRE_RUN)
        assert report["layers"] == {"direct":1}
        candidate, after = run()
        dispatch(model, CallbacksMP.ON_CLEANUP)
        assert not layer.comfy_force_forward
    assert before == 2*patches and after == patches
    assert not model.callbacks and owned == ("comfy_force_forward" in vars(layer))
    assert torch.equal(saved,layer.weight._qdata)
    reverted, calls = run()
    assert torch.equal(candidate,original) and torch.equal(candidate,reverted) and calls == before


@torch.inference_mode()
def test_dont_disable_existing_fusion_or_custom_paths(tmp_path):
    layer, model = create(tmp_path, 0)
    assert _eligibility(layer) == "no_dynamic_patch"
    layer.weight_function = [lambda w:w]
    assert _eligibility(layer) == "custom_patch"
    layer._v = object()
    assert _eligibility(layer) == "alternate_residency"
    del layer._v
    layer.comfy_force_forward = True
    assert _eligibility(layer) == "already_direct"
    with one_cast_session(model):
        dispatch(model, CallbacksMP.ON_PRE_RUN)
    assert layer.comfy_force_forward


def test_cancel_restores_instance_flag_and_hooks(tmp_path):
    layer, model = create(tmp_path, 1)
    assert _eligibility(layer) == "not_inference"
    layer.comfy_force_forward = False
    with pytest.raises(RuntimeError, match="abort"), torch.inference_mode(), one_cast_session(model):
        dispatch(model, CallbacksMP.ON_PRE_RUN)
        assert layer.comfy_force_forward
        raise RuntimeError("abort")
    assert vars(layer)["comfy_force_forward"] is False
    assert not model.callbacks
