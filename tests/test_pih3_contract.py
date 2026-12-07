"""CPU tests of opt-in pi-H3 contract; original CUDA evidence is separate."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import comfy.lora
from comfy.model_patcher import ModelPatcher
from comfy.model_sampling import ModelSamplingAV
from h3_audio_t8_pkg.pih3_contract import PROFILES, classify, overlays, schedule, target_key
from h3_audio_t8_pkg.pih3_dwd import _CAPTURE, TRANSFORMER_KEY, propagate_capture, sample_with_pixels


# Actual video sigma tensors captured from the pinned source CUDA runs.
@pytest.mark.parametrize("recipe, expected", [
    ("1.0 / 2 steps", [.9937667251,.8653398752,0]),
    ("1.0 / 4 steps", [.9965397716,.9644513130,.8992974162,.6956521869,0]),
    ("1.5 / 2 steps", [1,.8571428571,0]),
    ("1.5 / 4 steps", [1,.9677419662,.9000000358,.6666666865,0]),
])
def test_native_recipe(recipe, expected):
    steps,mx,tail=PROFILES[recipe]
    model=ModelSamplingAV();model.set_parameters(shift=12,audio_shift=3)
    got=schedule(model,steps,0,mx,tail)
    assert got.tolist()==pytest.approx(expected,abs=6e-6)
    assert model.audio_scale==4


def fake_unknown_model():
    class NonStockDisplayModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.diffusion_model = nn.Module()
            self.diffusion_model.final_layer=nn.Module()
            self.diffusion_model.final_layer.norm=nn.LayerNorm(5)
            block=nn.Module()
            block.attn=nn.Module()
            block.attn.qkv_proj=nn.Linear(5,12,bias=False)
            block.mlp=nn.Module()
            block.mlp.fc1=nn.Linear(5,6,bias=False)
            self.diffusion_model.blocks=nn.ModuleList([block])
    return ModelPatcher(NonStockDisplayModel(),torch.device("cpu"),torch.device("cpu"))


def test_overlay_shape_not_model_name_preexisting_patch_order_and_split_qkv():
    model=fake_unknown_model()
    key="diffusion_model.final_layer.norm.weight"
    model.add_patches({key:("diff",(torch.full((5,),2.),))},.5)
    earlier=tuple(model.patches[key])
    d={"norm_out.norm.weight":torch.full((5,),3.)}
    for name,val in (("attn.to_k",1.),("attn.to_v",2.),("ff.net.0.proj",3.)):
        root=f"transformer_blocks.0.{name}"
        d[root+".lora_A.weight"]=torch.ones((1,5))
        d[root+".lora_B.weight"]=torch.arange(6.).reshape(6,1) if name.startswith("ff") else torch.full((4,1),val)
    clone,head,r=overlays(model,d,.5)
    assert head=={} and tuple(model.patches[key])==earlier and tuple(clone.patches[key][1:])==earlier
    assert r["lora_layers"]==3 and r["unmatched_tensors"]==[]
    result=comfy.lora.calculate_weight(clone.patches[key],torch.ones(5),key)
    assert result.tolist()==[4.]*5
    qkv_key="diffusion_model.blocks.0.attn.qkv_proj.weight"
    qkv=comfy.lora.calculate_weight(clone.patches[qkv_key],torch.zeros((12,5)),qkv_key)
    assert not qkv[:4].any() and qkv[4:8].unique().tolist()==[.5] and qkv[8:].unique().tolist()==[1.]
    up_key="diffusion_model.blocks.0.mlp.fc1.weight"
    up=comfy.lora.calculate_weight(clone.patches[up_key],torch.zeros((6,5)),up_key)
    assert up[:,0].tolist()==[1.5,2.,2.5,0.,.5,1.]


def test_real_shape_and_unpaired_errors_and_explicit_unmatched_receipt():
    model=fake_unknown_model()
    with pytest.raises(ValueError,match="shape"):
        overlays(model,{"norm_out.norm.weight":torch.ones(6)},1.)
    with pytest.raises(ValueError,match="Incomplete"):
        classify({"blocks.0.test.lora_A.weight":torch.ones((1,2))})
    with pytest.raises(ValueError,match="raw time"):
        schedule(ModelSamplingAV(),4,.5,.4,.5)
    _,_,r=overlays(model,{"norm_out.norm.weight":torch.ones(5),"unknown.weight":torch.ones(1)},1.)
    assert r["unmatched_tensors"]==["unknown.weight"]


def test_capture_returns_direct_pixels_without_mutating_saved_latent_or_transport():
    prior=object()
    sentinel=object()
    opts={TRANSFORMER_KEY:prior,"untouched":1}
    class Exe:
        class_obj=SimpleNamespace(model_options={"transformer_options":opts})
        def __call__(self):
            holder=opts[TRANSFORMER_KEY]
            assert holder is not prior and holder is _CAPTURE.get()
            holder.count=1
            holder.pixels=torch.ones((1,4,4,3),dtype=torch.float16)
            return sentinel
    latent,imgs=sample_with_pixels(lambda:propagate_capture(Exe()))
    assert latent is sentinel and imgs.dtype==torch.float32 and imgs.shape==(1,4,4,3)
    assert opts=={TRANSFORMER_KEY:prior,"untouched":1} and _CAPTURE.get() is None
    with pytest.raises(RuntimeError,match="No unique"):
        sample_with_pixels(lambda:sentinel)
    assert _CAPTURE.get() is None
