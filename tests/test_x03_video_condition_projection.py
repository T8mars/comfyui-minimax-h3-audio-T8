"""Tests of the X03 bridge's actual H3 token layout and scoped donor mutation."""
import types

import pytest
import torch
from safetensors.torch import save_file

from h3_audio_t8_pkg.x03_projection import H3Presentation, read_projection
from h3_audio_t8_pkg.x03_video_clip import H3ProjectedClip, scope_attr


def make_projection(tmp_path, *, mode, taps=(2,), no_scale=False):
    c=4
    take=c*len(taps)
    sink=torch.full((5120,),5.)
    if mode=="plato":
        arrays={"R":torch.ones(take,5120),"donor_mean":torch.zeros(take),
                "target_mean":torch.zeros(5120),"scale":torch.ones(1),"sink_out":sink}
        meta={"donor_layers":str(list(taps)),"d_donor":str(c)}
    else:
        arrays={"W":torch.ones(c,5120),"mean_in":torch.zeros(c),"std_in":torch.zeros(c) if no_scale else torch.ones(c),
                "mean_out":torch.zeros(5120),"std_out":torch.ones(5120),"sink_out":sink}
        meta={"tap":str(taps[0])}
    file=tmp_path/(mode+".safetensors")
    save_file(arrays,str(file),metadata=meta)
    return file


def test_projection_requires_real_tensor_width_and_documented_format(tmp_path):
    s=read_projection(make_projection(tmp_path,mode="plato",taps=(3,1)))
    assert s.taps==(3,1) and s.per_tap_width==4 and not s.accepts_visual_tokens
    x=torch.zeros((1,3,4))
    full=s.apply((x,x+2))
    assert full[0,0].unique().tolist()==[5.] and full[0,1].unique().tolist()==[8.]
    with pytest.raises(ValueError,match="channels"):
        s.apply((torch.zeros((1,3,3)),)*2)
    with pytest.raises(ValueError,match="hidden layers"):
        s.apply(x)
    with pytest.raises(ValueError,match="positive"):
        read_projection(make_projection(tmp_path,mode="clipproj",no_scale=True))


def test_dialogue_ids_and_actual_reference_order(tmp_path):
    s=read_projection(make_projection(tmp_path,mode="clipproj"))
    p=H3Presentation()
    a=torch.zeros((1,32,32,3));b=torch.ones_like(a)
    q=p.tokenize("<d>我们准备好了。</d>",donor_key="native",spec=s,vocab_rows=151936,images=(a,b))
    flat=[x[0] for x in q["native"][0]]
    assert flat.count(151669)==flat.count(151670)==1
    embeds=[x["data"] for x in flat if isinstance(x,dict)]
    assert len(embeds)==2 and embeds[0] is a and embeds[1] is b
    refused=read_projection(make_projection(tmp_path,mode="plato"))
    with pytest.raises(ValueError,match="text only"):
        p.tokenize("scene",donor_key="a",spec=refused,vocab_rows=151936,images=(a,b))
    with pytest.raises(ValueError,match="outside donor embedding"):
        p.tokenize("<d>x</d>",donor_key="a",spec=s,vocab_rows=151669)


class FakeTransformer:
    def get_input_embeddings(self):return types.SimpleNamespace(weight=torch.empty(2,4))
    def forward(self,rows,*,embeds_info):
        return rows
class FakeSub:
    def __init__(self):
        self.transformer=FakeTransformer()
        self.layer="original"
        self.layer_idx=3
        self.layer_norm_hidden_state=True
        self.execution_device="original-device"
        self.num_layers=4
        self.raise_later=False
    def encode_token_weights(self,pairs):
        assert self.layer==[1,3] and not self.layer_norm_hidden_state
        assert self.execution_device=="requested-device"
        raw=torch.stack([torch.ones((1,3,4)),torch.zeros((1,3,4))],dim=1)
        encoded=self.transformer.forward(raw,embeds_info=[])
        if self.raise_later:raise RuntimeError("mock donor encode error")
        return encoded,None,{"old_encoder_field":"preserve"}
class FakeSource:
    clip="user_custom_donor_slot"
    def __init__(self):self.user_custom_donor_slot=FakeSub()
class FakeCLIP:
    def __init__(self):self.cond_stage_model=FakeSource()
    def clone(self):
        c=object.__new__(type(self));c.cond_stage_model=self.cond_stage_model
        return c
    def encode_from_tokens_scheduled(self,tokens,**kwargs):
        self.cond_stage_model.reset_clip_options()
        self.cond_stage_model.set_clip_options({"execution_device":"requested-device"})
        h,p,m=self.cond_stage_model.encode_token_weights(tokens)
        return [[h,{**m,"preserved_from_core_schedule":True}]]


def test_cloned_encoder_keeps_schedule_and_restores_original_hooks(tmp_path):
    src=FakeCLIP()
    donor=src.cond_stage_model.user_custom_donor_slot
    original_method=donor.transformer.forward
    spec=read_projection(make_projection(tmp_path,mode="plato",taps=(3,1)))
    clip=H3ProjectedClip(src,spec,presentation=object())
    assert clip._clip.cond_stage_model is not src.cond_stage_model
    assert "forward" not in vars(donor.transformer)
    tokens={"user_custom_donor_slot":[[(0,1.0),(0,1.0),(0,1.0)]]}
    result=clip.encode_from_tokens_scheduled(tokens)
    out,meta=result[0]
    assert out[0,1].unique().tolist()==[4.]
    assert meta["old_encoder_field"]=="preserve" and meta["preserved_from_core_schedule"]
    assert meta["minimax_token_tags"].tolist()==[1,1,1]
    assert donor.transformer.forward==original_method and "forward" not in vars(donor.transformer)
    assert donor.layer=="original" and donor.execution_device=="original-device" and donor.layer_norm_hidden_state
    donor.raise_later=True
    with pytest.raises(RuntimeError,match="mock donor"):
        clip.encode_from_tokens_scheduled(tokens)
    assert donor.layer_idx==3 and donor.layer=="original" and donor.transformer.forward==original_method


def test_scoped_attribute_handles_existing_user_patch_and_inherited_method():
    class Shim:
        def f(self):return "delegate"
    o=Shim()
    with scope_attr(o,"f",lambda:"temporary"):
        assert o.f()=="temporary"
    assert o.f()=="delegate" and "f" not in vars(o)
    v=lambda:"user supplied"
    o.f=v
    with pytest.raises(InterruptedError):
        with scope_attr(o,"f",lambda:"other"):
            raise InterruptedError()
    assert o.f is v
