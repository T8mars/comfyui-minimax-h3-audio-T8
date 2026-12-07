"""T8 native pi-H3 weight mapping and schedule without monkey-patching ComfyUI.

H3 tensor key conversions follow Hansheng Chen's Apache-2.0 piFlow:
https://github.com/Lakonik/ComfyUI-piFlow/tree/f259c78d494b16536626617104383ec0d88c0960
See docs/third_party/LakonLab-piFlow-LICENSE.txt.
"""
from __future__ import annotations

import math
import re

import torch

import comfy.lora
import comfy.ops
import comfy.utils

PROFILES = {"1.0 / 2 steps": (2, .93, .6), "1.0 / 4 steps": (4, .96, .6),
            "1.5 / 2 steps": (2, 1., .5), "1.5 / 4 steps": (4, 1., .5)}

_BLOCK = {
    "attn.to_out.0.weight": "attn.out_proj.weight",
    "attn.norm_q.weight": "attn.q_norm.weight",
    "attn.norm_k.weight": "attn.k_norm.weight",
    "ff.net.2.weight": "mlp.fc2.weight",
    "adaln_proj.folded_bias": "adaln_proj.linear.bias",
}
_TOP = {
    "proj_in.weight":"video_patch_proj.weight", "proj_in.bias":"video_patch_proj.bias",
    "audio_proj_in.weight":"audio_patch_proj.weight", "audio_proj_in.bias":"audio_patch_proj.bias",
    "context_embedder.weight":"condition_proj.weight", "context_embedder.bias":"condition_proj.bias",
    "time_embedder.table":"adaln_t_table", "norm_out.norm.weight":"final_layer.norm.weight",
    "norm_out.linear.weight":"final_layer.adaln_proj.linear.weight",
    "norm_out.linear.bias":"final_layer.adaln_proj.linear.bias", "norm_out.folded_bias":"final_layer.adaln_proj.linear.bias",
    "proj_out.weight":"final_layer.video_out.weight", "proj_out.bias":"final_layer.video_out.bias",
    "audio_proj_out.weight":"final_layer.audio_out.weight", "audio_proj_out.bias":"final_layer.audio_out.bias",
}
_BLOCK_KEY = re.compile(r"(transformer_blocks|token_refiner\.refiner_blocks)\.(\d+)\.(.+)")
_COUPLED = ((".lora_A.default.weight",".lora_B.default.weight"),
            (".lora_A.weight",".lora_B.weight"),
            (".lora_down.weight",".lora_up.weight"),
            (".lora_A",".lora_B"))
_MODIFIERS = (".alpha",".dora_scale")
_QUANT = (".comfy_quant",".weight_scale",".input_scale",".weight_scale_2",".scale_input",".scale_weight")
_PREFIX = "diffusion_model."


def schedule(model_sampling, steps, min_raw, max_raw, tail):
    """Map a linear raw clock with an explicit final-step scale via Core's model."""
    if steps < 1 or not all(math.isfinite(v) for v in (min_raw,max_raw,tail)) or not (0 <= min_raw < max_raw <= 1) or tail <= 0:
        raise ValueError("pi-H3 requires steps >=1, 0 <= min raw time < max <= 1, and positive tail scale")
    end = (max_raw-min_raw)*tail/(steps-1+tail)+min_raw
    raw = torch.linspace(max_raw,end,steps)
    sigmas = torch.tensor([model_sampling.percent_to_sigma(1.-v) for v in raw.tolist()])
    if not bool(torch.isfinite(sigmas).all() and (sigmas>0).all() and (sigmas[:-1]>sigmas[1:]).all()):
        raise ValueError("The connected sampling model must map pi-H3 raw times to positive descending sigmas")
    return torch.cat((sigmas,sigmas.new_zeros(1)))


def target_key(source, lookup):
    """Find a logical module key and optional packed output slice/GLU transform."""
    if source.startswith(_PREFIX):
        source = source[len(_PREFIX):]
    if source in _TOP:
        return _TOP[source],None,None
    hit = _BLOCK_KEY.fullmatch(source)
    if not hit:
        return source,None,None
    prefix,index,leaf = hit.groups()
    dest = f'{"blocks" if prefix=="transformer_blocks" else "token_refiner.blocks"}.{index}.'
    if leaf in ("attn.to_q.weight","attn.to_k.weight","attn.to_v.weight"):
        key = dest+"attn.qkv_proj.weight"
        w = lookup.get(key)
        if w is None:
            return key,None,None
        out = int(w.shape[0])
        if out % 3:
            raise ValueError(f"pi-H3 fused projection {key} has {out} rows; expected three equal Q/K/V slices")
        count = out//3
        return key, (0, count*("qkv".index(leaf[len("attn.to_")])), count), None
    if leaf=="ff.net.0.proj.weight":
        return dest+"mlp.fc1.weight",None,comfy.utils.swap_scale_shift
    return dest+_BLOCK.get(leaf,leaf),None,None


def classify(state):
    head={k:v for k,v in state.items() if k.startswith("dwd_")}
    body={k:v for k,v in state.items() if k not in head}
    roots = {}
    consumed = set()
    for name in body:
        for left,right in _COUPLED:
            suffix = left if name.endswith(left) else right if name.endswith(right) else None
            if suffix is not None:
                root = name[:-len(suffix)]
                if root + left not in body or root + right not in body:
                    raise ValueError(f"Incomplete pi-H3 adapter pair: {root + left} / {root + right}")
                if root in roots and roots[root] != (left,right):
                    raise ValueError(f"Multiple factor encodings for pi-H3 adapter layer {root}")
                roots[root] = (left,right)
                consumed.add(name)
                break
    for root in roots:
        consumed.update(root+s for s in _MODIFIERS if root+s in body)
    return {k:v for k,v in body.items() if k not in consumed}, roots, body, head


def load_tensor_module(module,state):
    """Keep source storage dtype; let Comfy's ops read its real quant descriptor."""
    for n,m in module.named_modules():
        p=n+"." if n else ""
        if hasattr(m,"factory_kwargs") and p+"weight" in state and p+"comfy_quant" not in state:
            dtype=state[p+"weight"].dtype
            m.factory_kwargs=dict(m.factory_kwargs,dtype=dtype)
            if m.bias is not None:
                m.bias=torch.nn.Parameter(torch.empty_like(m.bias,dtype=dtype),requires_grad=False)
    missing,extra=module.load_state_dict(state,strict=False,assign=True)
    if missing or extra:
        raise ValueError(f"pi-H3 tensor module state mismatch: missing={missing}, extra={extra}")


def overlays(model,state,strength):
    dense, roots, body, head = classify(state)
    if not math.isfinite(strength):
        raise ValueError("pi-H3 LoRA strength must be finite")
    diffusion = model.get_model_object("diffusion_model")
    lookup = diffusion.state_dict()
    accepted, skipped, groups, parts = {}, [], {}, {}
    for src,t in dense.items():
        quant=next((s for s in _QUANT if src.endswith(s)), None)
        key,offset,transform=target_key(src[:-len(quant)]+".weight" if quant else src,lookup)
        if key not in lookup:
            skipped.append(src);continue
        if quant is not None:
            if offset is not None or transform is not None:
                raise ValueError(f"pi-H3 quantization descriptor needs a full native module: {src}")
            groups.setdefault(key,{})[quant[1:]]=t
            continue
        if transform is not None:
            t=transform(t)
        if offset is not None:
            parts.setdefault(key,[]).append((offset,t))
        else:
            if key in accepted:
                raise ValueError(f"Multiple full pi-H3 weights address {key}")
            accepted[key]=t
    for key,parts_at_key in parts.items():
        slices=sorted(parts_at_key,key=lambda p:p[0][1])
        if key in accepted or len(slices)!=3 or any(start!=i*sz or t.shape[dim]!=sz for i,((dim,start,sz),t) in enumerate(slices)):
            raise ValueError(f"pi-H3 replacement must supply all three packed slices of {key}")
        accepted[key]=torch.cat([t for _,t in slices],dim=0)
    for key,q in groups.items():
        if key not in accepted or "comfy_quant" not in q:
            raise ValueError(f"Missing pi-H3 quantized weight or descriptor for {key}")
        target=comfy.utils.get_attr(diffusion,key.removesuffix(".weight"))
        linear=comfy.ops.mixed_precision_ops().Linear(target.in_features,target.out_features,bias=False,device="cpu")
        load_tensor_module(linear,{**q,"weight":accepted[key]})
        accepted[key]=linear.weight.dequantize()
    for key,t in accepted.items():
        want=tuple(comfy.utils.get_attr(diffusion,key).shape)
        if tuple(t.shape)!=want:
            raise ValueError(f"pi-H3 requires {key} shape {want}, found {tuple(t.shape)}")
    patch_lookup, factors = {}, {}
    for root,(left,right) in roots.items():
        key,offset,transform=target_key(root+".weight",lookup)
        if key not in lookup:
            skipped.append(root);continue
        a,b=body[root+left],body[root+right]
        out,inp=comfy.utils.get_attr(diffusion,key).shape
        out=offset[2] if offset is not None else out
        if a.ndim!=2 or b.ndim!=2 or a.shape[0]!=b.shape[1] or a.shape[1]!=inp or b.shape[0]!=out:
            raise ValueError(f"pi-H3 LoRA {root}: A/B must map {inp} inputs to {out} outputs; got {tuple(a.shape)} / {tuple(b.shape)}")
        dest=_PREFIX+key
        patch_lookup[root]=dest if offset is None and transform is None else (dest,offset,transform)
        factors[root+".lora_A.weight"],factors[root+".lora_B.weight"]=a,b
        for s in _MODIFIERS:
            if root+s in body: factors[root+s]=body[root+s]
    patches=comfy.lora.load_lora(factors,patch_lookup)
    if len(patches)!=len(patch_lookup):
        raise RuntimeError("pi-H3 LoRA factor targets could not be registered bijectively")
    if not (accepted or patches or head):
        raise ValueError("No pi-H3 tensor or head could be applied to the connected model")
    chosen=model.clone()
    prefix={_PREFIX+k:("set",(v,)) for k,v in accepted.items()}
    current = {k: tuple(chosen.patches.get(k,())) for k in prefix}
    registered = set(chosen.add_patches(prefix,1.))
    if registered!=prefix.keys():
        raise RuntimeError(f"Could not bind dense pi-H3 weights to {sorted(prefix.keys()-registered)}")
    for k,previous in current.items():
        if previous:
            chosen.patches[k]=[chosen.patches[k][-1],*previous]
    registered_lora=set(chosen.add_patches(patches,strength))
    if registered_lora!=patches.keys():
        raise RuntimeError(f"Could not bind native pi-H3 factors to {sorted(map(str,patches.keys()-registered_lora))}")
    return chosen,head,{"dense_replacements":len(prefix),"lora_layers":len(patches),
        "quantized_body_layers":len(groups),"unmatched_tensors":sorted(skipped),
        "user_patch_entries_preserved_on_replacements":sum(map(len,current.values())),
        "strength_scope":"LoRA factors only; dense author base substitutions and optional pixel head are structural"}
