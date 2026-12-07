from copy import deepcopy
from pathlib import Path
import json
import subprocess
import sys

import pytest
from safetensors.torch import load_file, save_file
import torch
import torch.nn.functional as F

from h3_audio_t8_pkg.adaln_lora_rebase import (
    SafeSource, _basis, analyze, digest_file, write_projection,
)
from comfy.ldm.minimax.model import TimeEmbedder
from comfy import lora as core_lora, ops


MAIN="blocks.0.adaln_proj.linear"
FINAL="final_layer.adaln_proj.linear"
OTHER="diffusion_model.blocks.0.mlp.fc1.lora_A.weight"


def fixture(tmp_path):
    full=tmp_path/"dense.safetensors"
    curve=tmp_path/"curve.safetensors"
    path=tmp_path/"adapter.safetensors"
    generator=torch.Generator().manual_seed(185)
    def rand(*dims):
        return torch.randn(*dims,generator=generator)
    dense_weights={
        "proj_in.weight":rand(7,4), "proj_in.bias":rand(7),
        "proj_out.weight":rand(4,7), "proj_out.bias":rand(4),
    }
    core=TimeEmbedder(4,7,4,dtype=torch.float32,device=torch.device("cpu"),operations=ops.disable_weight_init)
    core.load_state_dict(dense_weights)
    def native(t):
        return F.silu(core(t)).detach()
    coords=native(torch.linspace(0,1,1025))
    table=coords[:,:2]*torch.tensor([0.75,1.1])+torch.tensor([.17,-.6])
    weights={"diffusion_model.time_embedder."+key:value for key,value in dense_weights.items()}
    compressed={"adaln_t_table":table.contiguous()}
    out={"diffusion_model."+MAIN+".lora_A.weight":torch.tensor([[.2,.4,0.,0.],[.1,-.65,0.,0.]]).to(torch.bfloat16),
         "diffusion_model."+MAIN+".lora_B.weight":rand(5,2).to(torch.bfloat16),
         "diffusion_model."+MAIN+".alpha":torch.tensor(1.625),
         "diffusion_model."+MAIN+".diff_b":rand(5)*.05,
         # Independent style for the final-layer head, no metadata-derived alpha.
         "lora_unet_final_layer_adaln_proj_linear.lora_down.weight":torch.tensor([[.7,.35,0.,0.]]),
         "lora_unet_final_layer_adaln_proj_linear.lora_up.weight":rand(3,1),
         OTHER:torch.tensor([[-0.,2.5]],dtype=torch.float32),
         "extra.byte_payload":torch.tensor([0,3,255],dtype=torch.uint8)}
    for module,n in ((MAIN,5),(FINAL,3)):
        for payload,width in ((weights,4),(compressed,2)):
            payload[module+".weight"]=torch.zeros(n,width)
            payload[module+".bias"]=torch.zeros(n)
    save_file(weights,full)
    save_file(compressed,curve)
    save_file(out,path,metadata={"ss_network_alpha":"17","author":"local fixture"})
    return full,curve,path,native


def _loaded_delta(state,module,width,rows,strength):
    prefix="diffusion_model."+module
    patches=core_lora.load_lora(state,{prefix:module+".weight"},log_missing=False)
    weight=core_lora.calculate_weight([(strength,patches[module+".weight"],1.0,None,None)],
                                      torch.zeros(rows,width),module+".weight")
    bias=core_lora.calculate_weight([(strength,patches[module+".bias"],1.0,None,None)],
                                    torch.zeros(rows),module+".bias")
    return weight,bias


def test_roundtrip_measures_real_core_affine_delta_and_preserves_payload(tmp_path):
    full,curve,path,native=fixture(tmp_path)
    initial = {item:digest_file(item) for item in (full,curve,path)}
    plan=analyze(path,full,curve,fp32_a=True,max_relative=.02,hash_checkpoints=True)
    assert plan.report['state']=="ready",plan.report
    assert plan.report['metadata_alpha']=="17"
    assert plan.report['matched']==2
    assert plan.report['target_basis']['checkpoint_sha256']==initial[curve]
    modules={row["module"]:row for row in plan.report["modules"]}
    assert modules[MAIN]["alpha_over_rank"]==.8125
    assert modules[FINAL]["alpha_over_rank"]==1.
    assert modules[MAIN]["bias_source"]=="explicit_diff_b"
    assert plan.report['projection']['fit_points']==1025
    assert sorted(x.suffix for x in tmp_path.iterdir())==['.safetensors']*3
    first=tmp_path/"converted.safetensors"
    with pytest.raises(ValueError,match='指纹'):
        write_projection(plan,first,"0"*64)
    report=write_projection(plan,first,plan.report["plan_sha256"])
    assert report["unchanged_non_adaln_tensors"]==2 and report["byte_preserved_adaln_tensors"]==3
    original=load_file(path)
    projected=load_file(first)
    assert SafeSource(first).metadata["compatible_main_sha256"]==initial[curve]
    assert torch.equal(original[OTHER].view(torch.int32),projected[OTHER].view(torch.int32))
    assert torch.equal(original["extra.byte_payload"],projected["extra.byte_payload"])
    assert torch.equal(original["diffusion_model."+MAIN+".lora_B.weight"],projected["diffusion_model."+MAIN+".lora_B.weight"])
    dates=torch.tensor([0.,0.0137,0.245037,0.5025,0.870109,1.0])
    full_basis=native(dates)
    compressed_basis=_basis(SafeSource(curve)).evaluate(dates).float()
    for strength in (-.35,1.25):
        source_w,source_b=_loaded_delta(original,MAIN,4,5,strength)
        measured_w,measured_b=_loaded_delta(projected,MAIN,2,5,strength)
        reference=F.linear(full_basis,source_w,source_b)
        measured=F.linear(compressed_basis,measured_w,measured_b)
        assert torch.allclose(reference,measured,atol=2e-5,rtol=1e-4)
    back=analyze(first,curve,full,fp32_a=True,max_relative=.02,hash_checkpoints=True)
    assert back.report['state']=="ready",back.report
    assert back.report["training_basis_status"]=="verified_previous_binding"
    roundtrip=tmp_path/"roundtrip.safetensors"
    write_projection(back,roundtrip,back.report['plan_sha256'])
    reverse=load_file(roundtrip)
    reverse_w,reverse_b=_loaded_delta(reverse,MAIN,4,5,1.)
    source_w,source_b=_loaded_delta(original,MAIN,4,5,1.)
    assert torch.allclose(F.linear(full_basis,reverse_w,reverse_b),
                          F.linear(full_basis,source_w,source_b),atol=2e-5,rtol=1e-4)
    assert initial=={path:digest_file(path) for path in initial}
    with pytest.raises(FileExistsError):
        write_projection(plan,first,plan.report["plan_sha256"])
    wrong=tmp_path/"wrong-curve.safetensors"
    model=load_file(curve)
    model['adaln_t_table']=model['adaln_t_table']+1
    save_file(model,wrong)
    with pytest.raises(ValueError,match='指定的源时间基'):
        analyze(first,wrong,full)


def test_unmatched_absent_same_basis_unsupported_and_lossy_are_distinct(tmp_path):
    full,curve,path,_=fixture(tmp_path)
    assert analyze(path,full,full).report["state"]=="same_basis"
    bad=tmp_path/"missing-heads.safetensors"
    save_file({"adaln_t_table":load_file(curve)["adaln_t_table"]},bad)
    unmatched=analyze(path,full,bad)
    assert unmatched.report["state"]=="incompatible" and unmatched.report["matched"]==0
    assert all("无匹配" in row["reason"] for row in unmatched.report["modules"])
    rejected=tmp_path/"never.safetensors"
    with pytest.raises(ValueError,match='未通过预检'):
        write_projection(unmatched,rejected,unmatched.report["plan_sha256"])
    none=tmp_path/"ordinary.safetensors"
    save_file({OTHER:load_file(path)[OTHER]},none)
    assert analyze(none,full,curve).report["state"]=="no_adaln"
    opaque=tmp_path/"dora-layout.safetensors"
    state=load_file(path)
    state["diffusion_model."+MAIN+".dora_scale"]=torch.ones(5)
    save_file(state,opaque)
    incompatible=analyze(opaque,full,curve)
    assert incompatible.report["state"]=="incompatible"
    assert incompatible.report["diagnostics"][0]["state"]=="unsupported_adaln_layout"
    state=load_file(curve)
    state["adaln_t_table"]=torch.zeros_like(state["adaln_t_table"])
    save_file(state,tmp_path/"constant.safetensors")
    too_lossy=analyze(path,full,tmp_path/"constant.safetensors",max_relative=.1)
    assert too_lossy.report["state"]=="incompatible"
    assert too_lossy.report["projection"]["rank"]==0
    assert any(row["residuals"]["grid"]["dynamic_relative"]>=.99 for row in too_lossy.report["modules"])
    assert not rejected.exists()


def test_cli_dry_run_creates_no_tensor_file_and_uses_actual_precise_plan(tmp_path):
    full,curve,path,_=fixture(tmp_path)
    command=[sys.executable,str(Path(__file__).resolve().parents[1]/"tools/rebase_h3_adaln_lora.py"),
             str(path),"--source-base",str(full),"--target-base",str(curve),"--fp32-a","--threads","1"]
    first=subprocess.run(command,capture_output=True,timeout=60,check=True,encoding="utf-8")
    result=json.loads(first.stdout)
    assert result["state"]=="ready" and len(list(tmp_path.glob('*.safetensors')))==3
    destination=tmp_path/"published.safetensors"
    response=subprocess.run(command+["--output",str(destination),"--expect-plan",result["plan_sha256"]],
                            capture_output=True,timeout=60,check=True,encoding="utf-8")
    assert json.loads(response.stdout)["output_sha256"]==digest_file(destination)
    assert not list(tmp_path.glob('*.part'))
    assert destination.is_file()
