"""Explicit per-run DWD result; no latent-fingerprint cache or global preview patches.

Pixel norm and output reshape follow Apache-2.0 ComfyUI-piFlow by Hansheng Chen.
The retained Sol decoder is in pih3_sol.py; see docs/third_party/LakonLab-piFlow-LICENSE.txt.
"""
from contextvars import ContextVar
import functools
import weakref

import torch
from torch import nn

import comfy.model_patcher
import comfy.ops
import comfy.patcher_extension

from .pih3_contract import load_tensor_module
from .pih3_sol import SolH3DWDHead

TRANSFORMER_KEY = "t8.pih3.pixels"
_CAPTURE = ContextVar("t8.pih3.run_capture", default=None)
_MISSING = object()


class Capture:
    def __init__(self):
        self.pixels = None
        self.count = 0


def sample_with_pixels(sample):
    """Delegate sample without changing either H3 latent stream."""
    holder=Capture()
    token=_CAPTURE.set(holder)
    try:
        result=sample()
        if holder.count!=1 or holder.pixels is None:
            raise RuntimeError("No unique positive last-step DWD frame batch was captured. "
                               "Connect a guider using T8's pi-H3 DWD adapter and a complete sampling schedule.")
        return result,holder.pixels.float()
    finally:
        _CAPTURE.reset(token)


def propagate_capture(executor, *args, **kwargs):
    holder=_CAPTURE.get()
    if holder is None:
        return executor(*args,**kwargs)
    # Guider guidance options are copied/merged by Core; a non-container holder
    # is deliberately shared to return pixels through that call, not globally.
    options=executor.class_obj.model_options.setdefault("transformer_options",{})
    previous=options.get(TRANSFORMER_KEY,_MISSING)
    options[TRANSFORMER_KEY]=holder
    try:
        return executor(*args,**kwargs)
    finally:
        if previous is _MISSING:
            options.pop(TRANSFORMER_KEY,None)
        else:
            options[TRANSFORMER_KEY]=previous


class NativeDWD(nn.Module):
    def __init__(self, state, norm_eps, device):
        super().__init__()
        norm=state.get("dwd_norm_out.linear.weight")
        if norm is None or norm.ndim!=2 or norm.shape[0]%2:
            raise ValueError("DWD requires a [2 * hidden, time_embed] output norm weight")
        hidden,t_dim=norm.shape[0]//2,norm.shape[1]
        if any(k.startswith(("dwd_linear_head.","first_frame_dwd_linear_head.")) for k in state):
            raise ValueError("This H3 DWD route requires a Sol pixel refiner, not a linear-only pixel head")
        lookup={k.removeprefix("dwd_pixel_refiner."):v for k,v in state.items() if k.startswith("dwd_pixel_refiner.")}
        if "register_tokens" not in lookup:
            raise ValueError("DWD pixel weights do not contain dwd_pixel_refiner.register_tokens")
        ops=comfy.ops.mixed_precision_ops()
        self.dwd_pixel_refiner=SolH3DWDHead.from_state_dict(lookup,hidden,(32,32),dtype=norm.dtype,device=device,operations=ops)
        self.dwd_norm_out=nn.Module()
        self.dwd_norm_out.linear=ops.Linear(t_dim,2*hidden,dtype=norm.dtype,device=device)
        self.norm_eps=norm_eps

    def pixels(self,h,t,mod_segments,layout):
        _,lt,lh,lw,_=layout.signature
        ranges=[(a,b) for a,b,name in layout.segments if name=="video"]
        if len(ranges)!=1:
            raise ValueError("DWD needs exactly one target video segment in the packed H3 layout")
        va,vb=ranges[0]
        rows=[r//3 for a,b,r in mod_segments if (a,b)==(va,vb)]
        if len(rows)!=1:
            raise ValueError("DWD needs one uniform modulation row for the target video")
        scale,shift=self.dwd_norm_out.linear(nn.functional.silu(t)).to(h.dtype).chunk(2,dim=-1)
        v=nn.functional.layer_norm(h[va:vb],h.shape[-1:],eps=self.norm_eps).mul_(1+scale[rows[0]]).add_(shift[rows[0]])
        x,geo,dims=self.dwd_pixel_refiner.expand(v[None],(lt,lh//2,lw//2))
        del v
        rgb=self.dwd_pixel_refiner.refine(x,geo,dims)[0]
        return rgb.add_(1).mul_(.5).permute(0,2,3,1).half()


def attach(model,state):
    final=model.get_model_object("diffusion_model.final_layer.norm")
    before=model.get_model_object("diffusion_model._run_blocks")
    if not callable(before):
        raise ValueError("DWD needs the H3 _run_blocks forwarding interface for packed final video features")
    expected=model.get_model_object("diffusion_model.final_layer.adaln_proj.linear").out_features
    norm_tensor=state.get("dwd_norm_out.linear.weight")
    if norm_tensor is not None and norm_tensor.shape[0]!=expected:
        raise ValueError(f"DWD output norm has {norm_tensor.shape[0]} rows; H3 video feature modulation expects {expected}")
    mod=NativeDWD(state,final.eps,model.offload_device)
    load_tensor_module(mod,state)
    patcher=comfy.model_patcher.CoreModelPatcher(mod,load_device=model.load_device,offload_device=model.offload_device)
    clone=model.clone()
    clone.set_additional_models("t8_pih3_dwd",[patcher])
    ref=weakref.ref(mod)

    @functools.wraps(before)
    def with_pixels(h,t_emb,mod_segments,layout,transformer_options):
        h=before(h,t_emb,mod_segments,layout,transformer_options)
        holder=transformer_options.get(TRANSFORMER_KEY)
        sigmas=transformer_options.get("sigmas")
        ss=transformer_options.get("sample_sigmas")
        if holder is not None and transformer_options.get("cond_or_uncond")==[0] and sigmas is not None and ss is not None:
            positive=ss[ss>0]
            if positive.numel() and torch.isclose(sigmas.flatten()[0].float(),positive[-1].float().to(sigmas.device)):
                if holder.count:
                    raise RuntimeError("DWD capture saw a second positive last-step forward; no ambiguous pixel result is returned")
                head=ref()
                if head is None:
                    raise RuntimeError("Attached DWD weights were unloaded before their last-step forward")
                holder.pixels=head.pixels(h,t_emb,mod_segments,layout)
                holder.count=1
        return h

    clone.add_object_patch("diffusion_model._run_blocks",with_pixels)
    clone.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE,"t8_pih3_dwd",propagate_capture)
    return clone
