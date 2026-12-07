import unittest

import pytest
import torch
from comfy.ldm.minimax import model as native
from h3_audio_t8_pkg.motion_reference_steer import Recipe,build_plan,roi_levels,steer,qkv,select
from test_h21_reference_step_cache import two_layers,positive,sample,equal

@pytest.fixture(autouse=True)
def simulation_cpu_only():
    torch.set_num_threads(2)
    with torch.no_grad():
        yield

def recipe(mode="feathered_roi",times="1-2",blocks="0-1",roi="0.23,0.2,.95,.82",feather=.35,
           reference_bias=.7,neighbor_bias=.5,v_gain=1.,query_chunk=5):
    return Recipe.parse(**locals())

class Test(unittest.TestCase):
    def test_manual_attention_softmax_oracle(self):
        torch.manual_seed(52)
        l=native.PackedLayout(5,4,8,12,3,refs=[{"kind":"image","latent_h":4,"latent_w":6},
             {"kind":"audio","ref_audio_t":2},{"kind":"video","latent_t":2,"latent_h":6,"latent_w":4,"ref_audio_t":0}])
        m=two_layers().model.diffusion_model.eval()
        a=m.blocks[0].attn
        x=torch.randn(l.seq_len,m.hidden_size)
        rope=native.rope_rotation_table(m.rope_freqs(l.position_ids,x.device),x.dtype)
        q,k,v=qkv(a,x,rope)
        assert l.seq_len>100
        outputs={}
        for mode in ("off","full_frame","feathered_roi","reference_v"):
            r=recipe(mode=mode,reference_bias=0 if mode=="off" else .7,
                     neighbor_bias=0 if mode=="off" else .5,v_gain=1.3 if mode=="reference_v" else 1.)
            p=build_plan(l,r)
            event={"biased_calls":0,"steered_block_calls":0,"biased_query_rows_per_layer":[],"v_gain_calls":0}
            got=steer(a,x,rope,{},p,r,event)
            refs=torch.zeros(l.seq_len,dtype=torch.bool)
            target={}
            for i,j,key in l.segments:
                if key=="ref_img":refs[i:j]=True
                if key=="video":
                    for row in range(i,j):
                        t=float(l.position_ids[row,0])
                        target.setdefault(t,[]).append(row)
            ts=list(target.values())
            bias=torch.zeros(l.seq_len,l.seq_len,dtype=torch.float64)
            vv=v.clone()
            if mode=="reference_v":vv[refs]*=1.3
            scored_count=0
            for idx,rs in enumerate(ts):
                if not 1<=idx<=2 or mode in {"off","reference_v"}:continue
                ycoord=sorted({float(l.position_ids[row,1]) for row in rs})
                xcoord=sorted({float(l.position_ids[row,2]) for row in rs})
                for row in rs:
                    frac=1.
                    if mode=="feathered_roi":
                        y=(ycoord.index(float(l.position_ids[row,1]))+.5)/len(ycoord)
                        x0=(xcoord.index(float(l.position_ids[row,2]))+.5)/len(xcoord)
                        left,top,right,bottom=r.rect
                        d1=min(x0-left,right-x0)/((right-left)*r.feather)
                        d2=min(y-top,bottom-y)/((bottom-top)*r.feather)
                        edge=max(0.,min(d1,d2,1.))
                        frac=round(4*edge*edge*(3-2*edge))/4
                    if frac:scored_count+=1
                    bias[row,refs]+=.7*frac
                    for other in (idx-1,idx+1):
                        if 0<=other<len(ts):bias[row,ts[other]]-=.5*frac
            scores=torch.einsum("qhd,khd->hqk",q.double(),k.double())/(a.head_dim**.5)
            ref=torch.einsum("hqk,khd->qhd",(scores+bias).softmax(dim=-1),vv.double()).flatten(1).float()
            expected=a.out_proj(ref)
            assert p.selected_rows==scored_count, (p.selected_rows,scored_count)
            torch.testing.assert_close(got,expected,rtol=1e-5,atol=3e-6)
            outputs[mode]=got
        assert not torch.equal(outputs["full_frame"],outputs["feathered_roi"])
        assert not torch.equal(outputs["off"],outputs["reference_v"])

    def test_roi_levels_with_permutation_hard_edges_and_empty_selection(self):
        yy,xx=torch.meshgrid(torch.arange(8),torch.arange(12),indexing="ij")
        p=torch.stack([torch.zeros(96),yy.flatten(),xx.flatten()],dim=1)
        r=(.12,.19,.8,.81)
        t=roi_levels(p,r,.35)
        assert set(t.tolist())>={0,1,2,3,4}
        shuffle=torch.randperm(len(p))
        assert torch.equal(roi_levels(p[shuffle],r,.35),t[shuffle])
        assert set(roi_levels(p,r,0).tolist())=={0,4}
        assert not roi_levels(p,(.01,.01,.02,.02),.1).any()

    def test_neighbor_only_on_audio_ref_or_no_reference(self):
        l=native.PackedLayout(5,3,4,8,3,refs=[])
        plan=build_plan(l,recipe("full_frame",times="1",reference_bias=2,neighbor_bias=.75))
        assert plan.selected_rows>0 and not plan.ref_spans
        assert all(g.ref_strength==0 and g.neighbor_strength==.75 for g in plan.groups)
        assert len(plan.groups[0].neighbors)==2
        no=build_plan(l,recipe("reference_v",v_gain=2))
        assert not no.groups and not no.ref_spans

    def test_actual_samplers_controls_and_preservation(self):
        bare=two_layers()
        bare.model.eval()
        pos=positive()
        before=sample(bare,pos)
        off,meta=select(bare,recipe("off"))
        assert off is bare and meta.result["status"]=="off_identity"
        for mode in ("full_frame","feathered_roi","reference_v"):
            cfg=recipe(mode,v_gain=1.22 if mode=="reference_v" else 1.)
            m,a=select(bare,cfg)
            s=sample(m,pos)
            assert not equal(s,before),mode
            assert len(a.result["evals"])==4
            for e in a.result["evals"]:
                assert e["steered_block_calls"]==2
                assert bool(e["biased_calls"])==(mode!="reference_v")
                assert bool(e["v_gain_calls"])==(mode=="reference_v")
        marker=[]
        def prior(args,extra):
            marker.append(True)
            return extra["original_block"](args)
        foreign=bare.clone()
        foreign.set_model_patch_replace(prior,"dit","double_block",0)
        installed,a=select(foreign,recipe("full_frame"))
        assert a.result["occupied"]==[0] and a.result["installed"]==[1]
        sample(installed,pos)
        assert len(marker)==4
        assert all(e["steered_block_calls"]==1 for e in a.result["evals"])
        assert equal(before,sample(bare,pos))
        assert not bare.object_patches and not bare.wrappers
        assert not torch.cuda.is_initialized()


def test_product_nodes_off_identity_and_runtime_audit_match_actual_sampling():
    import json
    from h3_audio_t8_pkg.nodes_motion_reference_steer import (
        MiniMaxH3MotionReferenceSteerEXPT8 as Apply,
        MiniMaxH3MotionReferenceSteerAuditEXPT8 as Report,
    )
    assert "off_identity" in Apply.execute(object(),"off").result[1]
    b=two_layers()
    b.model.eval()
    p=positive()
    assert Apply.execute(b).result[0] is b
    s,text=Apply.execute(b,mode="feathered_roi",latent_slices="1-2",blocks="0-1",
                         roi=".15,.13,.91,.86",reference_bias=.75,neighbor_bias=.55,v_gain=1.)
    assert s is not b and json.loads(text)["status"]=="configured_not_sampled"
    out=sample(s,p)
    audit=json.loads(Report.execute(s,out).result[0])
    assert audit["runtime_applied_blocks"]==8 and audit["direct_target_roi_is_not_output_protection"]
    assert audit["v_gain_is_global"] is False
    assert audit["evals"][0]["biased_calls"]>0
    assert not torch.cuda.is_initialized()


def test_invalid_geometry_is_not_silently_ignored_and_empty_roi_runtime_delegates():
    from h3_audio_t8_pkg.nodes_motion_reference_steer import MiniMaxH3MotionReferenceSteerEXPT8 as Apply
    from h3_audio_t8_pkg.motion_reference_steer import audit_model
    b=two_layers()
    b.model.eval()
    p=positive()
    with pytest.raises(ValueError, match="ROI bounds"):
        Apply.execute(b,mode="feathered_roi",latent_slices="0-2",blocks="0",roi="0.5,0,0.4,1",reference_bias=1.)
    with pytest.raises(ValueError, match="finite"):
        recipe(reference_bias=float("nan"))
    with pytest.raises(ValueError, match="ascending"):
        recipe(times="5-1")
    assert select(object(),recipe("full_frame"))[1].snapshot()["reason"]=="no_observable_model_patch_api"
    z,_=Apply.execute(b,mode="feathered_roi",latent_slices="0-2",blocks="0",roi="0.01,0.01,0.02,0.02",reference_bias=1.)
    assert equal(sample(b,p),sample(z,p))
    r=audit_model(z)
    assert r["runtime_applied_blocks"]==0
    assert all(x["delegations"].get("no_selected_bias_or_reference_values")==1 for x in r["evals"])
