"""H3 experimental reference motion steering; ROI applies only to direct additive logit bias."""
from dataclasses import dataclass, field
from contextvars import ContextVar
import copy
import logging
import math,re
import threading
import torch
from comfy import model_management, model_prefetch, quant_ops
from comfy.ldm.minimax import model as h3
from comfy.ldm.modules.attention import AttentionTensorContainer, attention_pytorch
from comfy.patcher_extension import WrappersMP

MODES=("off","full_frame","feathered_roi","reference_v")
KEY="t8.h3_motion_reference_steer"
SCHEMA=KEY+".v1"
LOG=logging.getLogger(__name__)
_REQUEST=ContextVar(KEY,default=None)
_FORWARD=ContextVar(KEY+".forward",default=None)

def indices(text):
    if not str(text).strip():
        return ()
    spans=[]
    for item in text.split(","):
        match=re.fullmatch(r"\s*(\d+)(?:\s*-\s*(\d+))?\s*",item)
        if match is None:
            raise ValueError("Expected zero-based comma-separated indices or inclusive ranges")
        a=int(match[1]); b=int(match[2] or match[1])
        if a>b:
            raise ValueError("Index ranges must be ascending")
        spans.append((a,b))
    return tuple(spans)

def rectangle(text):
    bits=tuple(float(x.strip()) for x in str(text).split(","))
    if len(bits)!=4 or not all(math.isfinite(x) for x in bits):
        raise ValueError("ROI needs four finite normalized x0,y0,x1,y1 coordinates")
    x0,y0,x1,y1=bits
    if not (0<=x0<x1<=1 and 0<=y0<y1<=1):
        raise ValueError("ROI bounds must satisfy x0<x1 and y0<y1 within [0,1]")
    return bits

@dataclass(frozen=True)
class Recipe:
    mode:str
    slices:tuple
    blocks:tuple
    rect:tuple | None
    feather:float
    reference_bias:float
    neighbor_bias:float
    v_gain:float
    query_chunk:int

    @classmethod
    def parse(cls,mode,times,blocks,roi,feather,reference_bias,neighbor_bias,v_gain,query_chunk):
        if mode not in MODES:
            raise ValueError("Unknown motion reference steering mode")
        f,r,n,v=map(float,(feather,reference_bias,neighbor_bias,v_gain))
        if not all(math.isfinite(i) for i in (f,r,n,v)) or not 0<=f<=.5 or v<0:
            raise ValueError("Expected finite biases, reference V gain ≥0, and feather within [0,.5]")
        if int(query_chunk)!=query_chunk or int(query_chunk)<1:
            raise ValueError("Query chunk needs a positive number of rows")
        return cls(mode,indices(times),indices(blocks),rectangle(roi) if mode=="feathered_roi" else None,
                   f,0.0 if mode=="reference_v" else r,0.0 if mode=="reference_v" else n,v,int(query_chunk))

    def inactive(self):
        return self.mode=="off" or (not self.reference_bias and not self.neighbor_bias and self.v_gain==1)

@dataclass
class Group:
    rows:torch.Tensor
    ref_strength:float
    neighbor_strength:float
    neighbors:tuple
    time_index:int
    level:float

@dataclass
class Plan:
    groups:list
    plain:torch.Tensor | None
    ref_spans:tuple
    video_times:tuple
    selected_rows:int=0

def picked(index,spans):
    return any(lo<=index<=hi for lo,hi in spans)

def roi_levels(p,rect,feather):
    # Space coordinates in RoPE are normalized by grid area rather than pixels.
    axes=[]
    for dim in (2,1):
        coords,relabel=torch.unique(p[:,dim],sorted=True,return_inverse=True)
        axes.append((relabel.to(torch.float64)+.5)/coords.numel())
    x,y=axes
    ax,ay,bx,by=rect
    inside=(x>=ax)&(x<bx)&(y>=ay)&(y<by)
    if feather==0:return inside.to(torch.int64)*4
    width=(bx-ax)*feather; height=(by-ay)*feather
    edge=torch.minimum(torch.minimum(x-ax,bx-x)/width,torch.minimum(y-ay,by-y)/height).clamp(0,1)
    return (torch.round(4*edge**2*(3-2*edge)).to(torch.int64))*inside

def build_plan(layout,recipe):
    s=layout.seq_len
    ref=[]; vs=None; cursor=0
    for lo,hi,kind in layout.segments:
        if lo!=cursor or not lo<=hi<=s:
            raise ValueError("Invalid H3 packed sequence boundaries")
        cursor=hi
        if kind=="ref_img" and hi>lo:ref.append((lo,hi))
        if kind=="video" and hi>lo:
            if vs is not None:raise ValueError("Expected a single packed target video span")
            vs=(lo,hi)
    if cursor!=s or layout.position_ids.shape!=(s,3):
        raise ValueError("H3 position rows do not cover the packed sequence")
    if vs is None or not (recipe.reference_bias and ref or recipe.neighbor_bias):
        return Plan([],None,tuple(ref),())
    start,end=vs
    pos=layout.position_ids[start:end].detach().cpu()
    clock=pos[:,0]
    changes=(torch.nonzero(clock[:-1]!=clock[1:]).flatten()+start+1).tolist()
    times=tuple(zip((start,*changes),(*changes,end),strict=True))
    chosen=torch.zeros(s,dtype=torch.bool)
    groups=[]
    for i,(lo,hi) in enumerate(times):
        if not picked(i,recipe.slices):continue
        ns=tuple(times[j] for j in (i-1,i+1) if 0<=j<len(times))
        ref_strength=recipe.reference_bias if ref else 0.
        nb_strength=recipe.neighbor_bias if ns else 0.
        if not ref_strength and not nb_strength:continue
        weights=(roi_levels(pos[lo-start:hi-start],recipe.rect,recipe.feather) if recipe.rect is not None
                 else torch.full((hi-lo,),4,dtype=torch.int64))
        for level in (1,2,3,4):
            rows=torch.nonzero(weights==level).flatten()+lo
            if rows.numel():
                chosen[rows]=True
                w=level/4
                groups.append(Group(rows,ref_strength*w,nb_strength*w,ns,i,w))
    plain=(~chosen).nonzero().flatten() if groups else None
    return Plan(groups,plain,tuple(ref),times,int(chosen.sum()))

def key_mask(n,device,group,ref):
    # 8-aligned backing stride for mask-capable efficient SDPA.
    width=(n+7)//8*8
    m=torch.zeros((1,1,1,width),device=device,dtype=torch.float32)[...,:n]
    if group.ref_strength:
        for lo,hi in ref:m[...,lo:hi]=group.ref_strength
    if group.neighbor_strength:
        for lo,hi in group.neighbors:m[...,lo:hi]-=group.neighbor_strength
    return m

def qkv(attn,x,rope):
    n=x.shape[0]; h,d=attn.heads,attn.head_dim
    q,k,v=attn.qkv_proj(x).split(h*d,dim=-1)
    q,k=q.view(1,n,h,d),k.view(1,n,h,d)
    if rope is None:
        q,k=attn.q_norm(q),attn.k_norm(k)
    else:
        wq=model_management.cast_to(attn.q_norm.weight,device=x.device)
        wk=model_management.cast_to(attn.k_norm.weight,device=x.device)
        quant_ops.ck.rms_rope_split_half_(q,k,rope,wq,wk,epsilon=attn.q_norm.eps,rot_dim=rope.shape[-3]*2)
    return q[0],k[0],v.view(n,h,d)

def raw(attn,q,k,v,opts,mask=None):
    pack=lambda z:z.transpose(0,1).unsqueeze(0)
    if mask is not None:
        return attention_pytorch(pack(q),pack(k),pack(v),attn.heads,mask=mask,skip_reshape=True,
                                 transformer_options=opts).squeeze(0)
    pack_native=lambda z:AttentionTensorContainer(pack(z))
    return h3.optimized_attention(pack_native(q),pack_native(k),pack_native(v),attn.heads,mask=None,skip_reshape=True,
                                  preferred_attention=attn.comfy_attention,transformer_options=opts).squeeze(0)

def steer(attn,x,rope,opts,plan,recipe,event):
    q,k,v=qkv(attn,x,rope)
    if recipe.v_gain!=1:
        for lo,hi in plan.ref_spans:
            v[lo:hi].mul_(recipe.v_gain)
    n=x.shape[0]
    if not plan.groups:
        out=raw(attn,q,k,v,opts)
    else:
        out=q.new_empty((n,attn.heads*attn.head_dim))
        if plan.plain.numel():
            ids=plan.plain.to(q.device)
            out.index_copy_(0,ids,raw(attn,q.index_select(0,ids),k,v,opts))
        for g in plan.groups:
            mask=key_mask(n,q.device,g,plan.ref_spans)
            for rows in g.rows.split(recipe.query_chunk):
                ids=rows.to(q.device)
                out.index_copy_(0,ids,raw(attn,q.index_select(0,ids),k,v,opts,mask))
                event["biased_calls"]+=1
    event["steered_block_calls"]+=1
    event["biased_query_rows_per_layer"].append(plan.selected_rows)
    if recipe.v_gain!=1 and plan.ref_spans:event["v_gain_calls"]+=1
    return attn.out_proj(out)

@dataclass
class Audit:
    result: dict = field(default_factory=dict)
    lock: object = field(default_factory=threading.Lock)

    def publish(self, **record):
        with self.lock:
            self.result = {"schema": SCHEMA, **record}

    def snapshot(self):
        with self.lock:
            return copy.deepcopy(self.result)


def audit_model(model):
    getter = getattr(model, "get_attachment", None)
    audit = getter(KEY) if callable(getter) else None
    return audit.snapshot() if isinstance(audit, Audit) else {"schema": SCHEMA, "status": "not_installed"}


def select(model,recipe):
    audit=Audit()
    def delegated(reason):
        LOG.warning("H3 Motion Ref-Steer delegates without changing the selected MODEL: %s", reason)
        audit.publish(status="delegated", reason=reason)
        return model,audit

    if recipe.inactive():
        audit.publish(status="off_identity")
        return model,audit
    patch_api=("get_model_object","get_attachment","clone","set_attachments",
               "set_model_patch_replace","add_wrapper_with_key")
    if not all(callable(getattr(model,k,None)) for k in patch_api):
        return delegated("no_observable_model_patch_api")
    if model.get_attachment(KEY) is not None:
        return delegated("existing_steering_node_retained")
    try:
        net=model.get_model_object("diffusion_model")
        runner=model.get_model_object("diffusion_model._run_blocks")
    except (AttributeError,KeyError):
        return delegated("no_packed_runner")
    if getattr(runner,"__func__",None) is not h3.MiniMaxH3Model._run_blocks:
        return delegated("existing_run_blocks_owner")
    trans=model.model_options.get("transformer_options",{})
    replaced=trans.get("patches_replace",{}).get("dit",{})
    candidates=[i for i in range(len(net.blocks)) if picked(i,recipe.blocks)]
    occupied=[i for i in candidates if ("double_block",i) in replaced]
    active=[i for i in candidates if i not in occupied]
    if not active:
        return delegated("no_unoccupied_selected_blocks")
    audit.publish(status="configured_not_sampled",chosen=candidates,installed=active,occupied=occupied,
        requested=recipe.mode, v_gain_is_global=recipe.v_gain!=1)
    selected=model.clone()

    def outer(ex,*args,**kwargs):
        events=[]
        session_token=_REQUEST.set((audit,events))
        ok=False
        try:
            result=ex(*args,**kwargs)
            ok=True
            return result
        finally:
            _REQUEST.reset(session_token)
            audit.publish(status="completed" if ok and events else "failed" if not ok else "not_consumed",
                          requested=recipe.mode, chosen=candidates, installed=active, occupied=occupied,
                          evals=events, v_gain_is_global=recipe.v_gain!=1,
                          runtime_applied_blocks=sum(d["steered_block_calls"] for d in events),
                          direct_target_roi_is_not_output_protection=True)

    def diffusion(ex,*args,**kwargs):
        request=_REQUEST.get()
        if not request or request[0] is not audit:return ex(*args,**kwargs)
        event={"steered_block_calls":0,"biased_calls":0,"v_gain_calls":0,
               "biased_query_rows_per_layer":[],"delegations":{}}
        request[1].append(event)
        token=_FORWARD.set((audit,event,{}))
        try:return ex(*args,**kwargs)
        finally:_FORWARD.reset(token)

    def wrap(i):
        def block(x,extra):
            original=extra["original_block"]
            state=_FORWARD.get()
            block_object=net.blocks[i]
            if not state or state[0] is not audit:return original(x)
            _,event,scratch=state
            opts=x["transformer_options"]
            mismatch=(x.get("attention") is not None or opts.get("optimized_attention_override") is not None or
                      getattr(block_object.forward,"__func__",None) is not h3.DiTBlock.forward or
                      getattr(block_object.attn.forward,"__func__",None) is not h3.Attention.forward or
                      any(getattr(z,key,None) for z in (block_object,block_object.attn)
                          for key in ("_forward_hooks","_forward_pre_hooks")))
            def fallback(reason):
                event["delegations"][reason]=event["delegations"].get(reason,0)+1
                return original(x)
            py_module=torch.nn.modules.module
            if mismatch or py_module._global_forward_hooks or py_module._global_forward_pre_hooks:
                return fallback("existing_attention_or_block_callable")
            if torch.is_grad_enabled() or net.training or getattr(model_management,"in_training",False):
                return fallback("training")
            if getattr(model_prefetch,"malloc_graph_enabled",lambda _:False)(x["img"].device):
                return fallback("active_allocation_graph")
            layout=x["layout"]
            key=id(layout)
            if key not in scratch:scratch[key]=(layout,build_plan(layout,recipe))
            _,plan=scratch[key]
            if not plan.groups and not (recipe.v_gain!=1 and plan.ref_spans):
                return fallback("no_selected_bias_or_reference_values")
            event["target_time_slices"]=len(plan.video_times)
            event["ref_visual_rows"]=sum(hi-lo for lo,hi in plan.ref_spans)
            event["levels"]=sorted({g.level for g in plan.groups})
            def injected(z,rope_freqs=None,transformer_options=None):
                return steer(block_object.attn,z,rope_freqs,transformer_options or opts,plan,recipe,event)
            return original({**x,"attention":injected})
        return block
    for i in active:selected.set_model_patch_replace(wrap(i),"dit","double_block",i)
    selected.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE,KEY,outer)
    selected.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL,KEY,diffusion)
    selected.set_attachments(KEY,audit)
    return selected,audit
