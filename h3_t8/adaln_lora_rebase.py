"""Offline affine rebase of MiniMax H3 AdaLN LoRA factors.

No model is patched or installed. Only affected AdaLN tensors are rewritten;
unrelated safetensors payloads are transferred without dtype conversion.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import struct
import tempfile

import torch
import torch.nn.functional as F
from safetensors import safe_open


SCHEMA = "t8.h3.adaln_lora_rebase.v1"
TIME_KEYS = ("proj_in.weight", "proj_in.bias", "proj_out.weight", "proj_out.bias")
MODULE = r"(?:blocks[.][0-9]+|final_layer)[.]adaln_proj[.]linear"
DOTTED = re.compile(rf"(?:^|[.])({MODULE})$")
UNDERSCORED = re.compile(r"^(?:lora_unet_)?(blocks_[0-9]+|final_layer)_adaln_proj_linear$")
FACTORS = {
    ".lora_A.weight": "a", ".lora_B.weight": "b",
    ".lora_A": "a", ".lora_B": "b",
    ".lora_A.default.weight": "a", ".lora_B.default.weight": "b",
    ".lora_down.weight": "a", ".lora_up.weight": "b",
    ".lora.down.weight": "a", ".lora.up.weight": "b",
    "_lora.down.weight": "a", "_lora.up.weight": "b",
    ".lora_linear_layer.down.weight": "a", ".lora_linear_layer.up.weight": "b",
    ".alpha": "alpha", ".diff_b": "bias",
}
FLOATS = {torch.float16:"F16", torch.bfloat16:"BF16", torch.float32:"F32", torch.float64:"F64"}
CHUNK = 8 * 1024 * 1024


def canonical(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",",":"), allow_nan=False).encode()


def digest_file(path):
    with Path(path).open("rb") as stream:
        return _stream(stream)


def _stream(source, output=None, size=None):
    digest = sha256()
    while size is None or size:
        data = source.read(CHUNK if size is None else min(CHUNK,size))
        if not data:
            if size:
                raise ValueError("safetensors 数据段提前结束")
            break
        digest.update(data)
        if output is not None:
            output.write(data)
        if size is not None:
            size -= len(data)
    return digest.hexdigest()


def _stamp(path):
    stat = path.stat()
    return stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns


class SafeSource:
    def __init__(self,path):
        self.path = Path(path).resolve(strict=True)
        self.stamp = _stamp(self.path)
        # Have the official parser validate offsets, dtype sizes and header
        # bounds before any manually addressed payload transfer.
        with safe_open(self.path,framework="pt",device="cpu") as handle:
            names = set(handle.keys())
            self.metadata = dict(handle.metadata() or {})
        with self.path.open("rb") as stream:
            length, = struct.unpack("<Q", stream.read(8))
            self.offset = length + 8
            self.tensors = json.loads(stream.read(length))
        self.tensors.pop("__metadata__",None)
        if set(self.tensors) != names:
            raise ValueError("safetensors 头部张量不一致")
        self.check()

    def check(self):
        if self.stamp != _stamp(self.path):
            raise ValueError(f"输入文件在读取期间变化：{self.path}")

    def shape(self,key):
        return tuple(self.tensors[key]["shape"])

    def copy(self,stream,key,output=None):
        low,high = self.tensors[key]["data_offsets"]
        stream.seek(self.offset+low)
        return _stream(stream,output,high-low)

    def sha(self):
        self.check()
        value = digest_file(self.path)
        self.check()
        return value


def _module(prefix):
    if match := DOTTED.search(prefix):
        return match[1]
    if match := UNDERSCORED.fullmatch(prefix):
        left = match[1]
        return (left.replace("_",".",1) if left.startswith("blocks_") else left)+".adaln_proj.linear"
    return None


def _projection_heads(source):
    result = {}
    for key in source.tensors:
        if not key.endswith(".weight"):
            continue
        module = _module(key[:-7])
        if module is None:
            continue
        if module in result:
            raise ValueError(f"底模含重复的 AdaLN 路径：{module}")
        result[module] = key
    return result


def _match_key(source,suffix,optional=False):
    keys=[key for key in source.tensors if key==suffix or key.endswith("."+suffix)]
    if not keys and optional:
        return None
    if len(keys)!=1:
        raise ValueError(f"底模缺少或重复的时间嵌入键：{suffix}")
    return keys[0]


def _float_tensor(handle,key):
    value=handle.get_tensor(key)
    if value.dtype not in FLOATS or not bool(torch.isfinite(value).all()):
        raise ValueError(f"投影要求有限浮点张量，实际不支持：{key}")
    return value


def _tensor_bytes(tensor):
    return tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


@dataclass
class Basis:
    mode: str
    named: dict
    weights: tuple
    digest: str
    width: int

    def evaluate(self,time):
        t=time.to(torch.float32)
        if self.mode=="curve":
            table=self.weights[0].float()
            pos=t.clamp(0,1)*(table.shape[0]-1)
            index=pos.floor().long().clamp(max=table.shape[0]-2)
            return torch.lerp(table[index],table[index+1],(pos-index).unsqueeze(-1)).double()
        wi,bi,wo,bo=(value.float() for value in self.weights)
        half=wi.shape[1]//2
        freqs=torch.exp(-math.log(10000.)*torch.arange(half,dtype=torch.float32)/half)
        phase=t[:,None]*freqs[None]
        base=torch.cat((phase.cos(),phase.sin()),dim=-1)
        return F.silu(F.linear(F.silu(F.linear(base,wi,bi)),wo,bo)).double()

    def info(self):
        return {"mode":self.mode,"width":self.width,"tensor_keys":self.named,"basis_sha256":self.digest}


def _basis(source):
    curve=_match_key(source,"adaln_t_table",optional=True)
    mode="curve" if curve else "dense"
    named={"adaln_t_table":curve} if curve else {key:_match_key(source,"time_embedder."+key) for key in TIME_KEYS}
    with safe_open(source.path,framework="pt",device="cpu") as handle:
        weights=tuple(_float_tensor(handle,key) for key in named.values())
    if curve:
        table=weights[0]
        if table.ndim!=2 or table.shape[0]<2 or table.shape[1]<1:
            raise ValueError("无效的 AdaLN 曲线表；需要 [网格点, 特征宽度]")
        width=table.shape[1]
    else:
        wi,bi,wo,bo=weights
        if (wi.ndim!=2 or wo.ndim!=2 or wi.shape[1]<2 or wi.shape[1]%2 or wo.shape[0]<1
            or bi.shape!=(wi.shape[0],) or wo.shape[1]!=wi.shape[0] or bo.shape!=(wo.shape[0],)):
            raise ValueError("底模时间嵌入权重尺寸与 MiniMax H3 双线性层不相符")
        width=wo.shape[0]
    identity=sha256(mode.encode())
    for key,tensor in zip(named,weights):
        identity.update(canonical([key,str(tensor.dtype),list(tensor.shape)]))
        identity.update(_tensor_bytes(tensor))
    source.check()
    return Basis(mode,named,weights,identity.hexdigest(),width)


def _adapters(source):
    groups={}
    rejected=[]
    for key in source.tensors:
        if "adaln_proj" not in key.lower():
            continue
        pair=next(((suffix,label) for suffix,label in FACTORS.items() if key.endswith(suffix)),None)
        if pair is None or (module:=_module(key[:-len(pair[0])])) is None:
            rejected.append({"key":key,"state":"unsupported_adaln_layout"})
            continue
        row=groups.setdefault(module,{"prefix":key[:-len(pair[0])],"keys":{}})
        if pair[1] in row["keys"] or row["prefix"]!=key[:-len(pair[0])]:
            rejected.append({"key":key,"module":module,"state":"ambiguous_adapter_keys"})
        else:
            row["keys"][pair[1]]=key
    return groups,rejected


def _time_grid(source,target):
    points=max([1025]+[b.weights[0].shape[0] for b in (source,target) if b.mode=="curve"])
    base=torch.linspace(0.,1.,points)
    middle=(base[:-1]+base[1:])*0.5
    native=[]
    for steps in (4,6,8,10,20,40):
        sigma=torch.linspace(1.,0.,steps+1)
        for shift in (3.,6.,12.):
            native.append(1.-shift*sigma/(1.+(shift-1.)*sigma))
    return {"grid":base,"midpoints":middle,"av_clocks":torch.unique(torch.cat(native))}


def _pseudoinverse(matrix,rcond):
    mean=matrix.mean(dim=0)
    u,s,v=torch.linalg.svd(matrix-mean,full_matrices=False)
    keep=s>s[0]*rcond
    count=int(keep.sum())
    if not count:
        return mean,matrix.new_zeros((matrix.shape[1],matrix.shape[0])),0,None
    inv=(v[keep].T/s[keep])@u[:,keep].T
    return mean,inv,count,float(s[0]/s[keep][-1])


def _moments(value,gram,offset_cross,offset_squared):
    total=float(((value.T@value)*gram).sum() + 2.*(value.sum(0)@offset_cross)
                + value.shape[0]*offset_squared)
    if not math.isfinite(total):
        raise ValueError("输出能量超出可计算范围，无法验证拟合残差")
    return max(0.,total)


def _residuals(source,target,b,alpha,old_bias,new_bias):
    b64=b.double()*alpha
    gram=b64.T@b64
    offset=new_bias-old_bias
    bias_cross=b64.T@old_bias
    bias_sq=old_bias@old_bias
    delta_cross=b64.T@offset
    delta_sq=offset@offset
    zero=bias_cross.new_zeros(bias_cross.shape)
    result={}
    for key,reference in source.items():
        error=target[key]-reference
        reference_energy=_moments(reference,gram,bias_cross,bias_sq)
        error_energy=_moments(error,gram,delta_cross,delta_sq)
        temporal=reference-reference.mean(0)
        temporal_error=error-error.mean(0)
        dynamic_energy=_moments(temporal,gram,zero,0.)
        dynamic_error=_moments(temporal_error,gram,zero,0.)
        ratio=math.sqrt(error_energy/reference_energy) if reference_energy else (0. if not error_energy else None)
        dynamic_ratio=math.sqrt(dynamic_error/dynamic_energy) if dynamic_energy else (0. if not dynamic_error else None)
        result[key]={"relative":ratio,"dynamic_relative":dynamic_ratio,
                     "rms":math.sqrt(error_energy/(reference.shape[0]*b.shape[0])),
                     "reference_rms":math.sqrt(reference_energy/(reference.shape[0]*b.shape[0]))}
    return result


def _valid_projection_heads(module,source,target,heads,source_basis,target_basis):
    src,tgt=heads[0].get(module),heads[1].get(module)
    if src is None or tgt is None:
        raise ValueError("源或目标底模无匹配的 AdaLN 模块")
    s,t=source.shape(src),target.shape(tgt)
    if (len(s)!=2 or len(t)!=2 or s[0]!=t[0] or s[0]<1
        or s[1]!=source_basis.width or t[1]!=target_basis.width):
        raise ValueError(f"AdaLN 行布局或基宽度不匹配：{s} → {t}")
    for file,key,shape in ((source,src,s),(target,tgt,t)):
        bias=key[:-7]+".bias"
        if bias not in file.tensors or file.shape(bias)!=(shape[0],):
            raise ValueError(f"底模没有可对应的 AdaLN bias：{bias}")
    return src,tgt,s,t


@dataclass
class Projection:
    adapter: SafeSource
    source: SafeSource
    target: SafeSource
    report: dict
    updates: dict
    moved: dict
    # Update: output tensor key -> value. Moved: output key -> original raw key.
    # All other original tensor keys are copied unchanged.


def analyze(adapter_path,source_path,target_path,*,rcond=1e-5,max_relative=0.20,fp32_a=False,hash_checkpoints=False):
    if not (math.isfinite(rcond) and 0.<rcond<1. and math.isfinite(max_relative) and max_relative>=0.):
        raise ValueError("rcond 或最大允许拟合误差不合法")
    adapter,source,target=map(SafeSource,(adapter_path,source_path,target_path))
    groups,diagnostics=_adapters(adapter)
    sb,tb=_basis(source),_basis(target)
    old_token=adapter.metadata.get("t8_adaln_target_basis_sha256")
    if old_token and old_token.lower()!=sb.digest:
        raise ValueError("适配器声明的上一目标基与这次指定的源时间基不匹配")
    old_checkpoint=adapter.metadata.get("compatible_main_sha256")
    source_sha=source.sha() if hash_checkpoints or old_checkpoint else None
    target_sha=(source_sha if target.path==source.path else target.sha()) if hash_checkpoints else None
    if old_checkpoint and old_checkpoint.lower()!=source_sha:
        raise ValueError("适配器声明已绑定的底模 SHA 与这次指定的源底模不匹配")
    same=sb.digest==tb.digest
    heads=(_projection_heads(source),_projection_heads(target))
    matches=[]
    rows=[]
    for module,group in sorted(groups.items()):
        row={"module":module,"keys":group["keys"]}
        rows.append(row)
        try:
            src,tgt,s,t=_valid_projection_heads(module,source,target,heads,sb,tb)
            row.update(source_key=src,target_key=tgt,source_shape=list(s),target_shape=list(t))
            keys=group["keys"]
            if ("a" in keys)!=("b" in keys) or ("alpha" in keys and "a" not in keys):
                raise ValueError("残缺的 A/B 或无对应权重的 alpha")
            if not any(k in keys for k in ("a","bias")):
                raise ValueError("没有一般 LoRA 权重对或 bias")
            matches.append((row,keys))
        except ValueError as error:
            row.update(state="unmatched",reason=str(error))
    report={"schema":SCHEMA,"source_lora":str(adapter.path),"source_lora_sha256":adapter.sha(),
            "source_model":str(source.path),"target_model":str(target.path),
            "source_basis":{**sb.info(),"checkpoint_sha256":source_sha},
            "target_basis":{**tb.info(),"checkpoint_sha256":target_sha},
            "training_basis_status":"verified_previous_binding" if old_checkpoint or old_token else "explicit_source_not_training_attestation",
            "rcond":rcond,"max_relative":max_relative,"fp32_a":fp32_a,"modules":rows,"diagnostics":diagnostics,
            "metadata_alpha":adapter.metadata.get("alpha",adapter.metadata.get("ss_network_alpha"))}
    updates,moved={},{}
    rank=None
    conditioning=None
    times=_time_grid(sb,tb) if matches and not same else None
    need_fit=bool(times and any("a" in keys for _,keys in matches))
    if need_fit:
        samples_s={label:sb.evaluate(t) for label,t in times.items()}
        samples_t={label:tb.evaluate(t) for label,t in times.items()}
        x=samples_s["grid"]
        xm=x.mean(0)
        ym,inv,rank,conditioning=_pseudoinverse(samples_t["grid"],rcond)
        transform=inv@(x-xm)
    with safe_open(adapter.path,framework="pt",device="cpu") as handle:
        for row,keys in matches:
            try:
                name="diffusion_model."+row["module"]
                count=row["target_shape"][0]
                old_bias=_float_tensor(handle,keys["bias"]).double() if "bias" in keys else torch.zeros(count,dtype=torch.float64)
                if old_bias.shape!=(count,):
                    raise ValueError("bias 形状和目标模态行数不相符")
                if "a" not in keys:
                    row.update(state="bias_only_passthrough",bias="unchanged")
                    if not same:
                        moved[name+".diff_b"]=keys["bias"]
                    continue
                a,b=(_float_tensor(handle,keys[k]) for k in ("a","b"))
                if (a.ndim!=2 or b.ndim!=2 or a.shape[1]!=sb.width
                    or a.shape[0]<1 or b.shape!=(count,a.shape[0])):
                    raise ValueError(f"LoRA A/B 与源基和目标行数不相符，得到 {list(a.shape)} / {list(b.shape)}")
                alpha=None
                if "alpha" in keys:
                    value=handle.get_tensor(keys["alpha"])
                    if value.numel()!=1:
                        raise ValueError("模块 alpha 必须是单个数值")
                    alpha=float(value.item())
                    if not math.isfinite(alpha):
                        raise ValueError("模块 alpha 不是有限值")
                scale=1. if alpha is None else alpha/a.shape[0]
                row.update(rank=a.shape[0],alpha=alpha,alpha_over_rank=scale,
                           bias_source="explicit_diff_b" if "bias" in keys else "implicit_zero")
                if same:
                    row.update(state="identical_basis",bias="unchanged")
                    continue
                a64=a.double()
                projected=(transform@a64.T).T
                # Preserve the rank and raw B/alpha. Recompute the intercept
                # against the persisted A, not against unrounded coefficients.
                stored=projected.to(torch.float32 if fp32_a else a.dtype)
                shift=xm@a64.T-ym@stored.double().T
                bias=(old_bias+(b.double()@shift)*scale).float()
                if not bool(torch.isfinite(stored).all() and torch.isfinite(bias).all()):
                    raise ValueError("目标精度溢出；不能保存非有限张量")
                reference={key:sample@a64.T for key,sample in samples_s.items()}
                predicted={key:sample@stored.double().T for key,sample in samples_t.items()}
                residual=_residuals(reference,predicted,b,scale,old_bias,bias.double())
                relative=[group[k] for group in residual.values() for k in ("relative","dynamic_relative")]
                unqualified=any(v is None or not math.isfinite(v) or v>max_relative for v in relative)
                row.update(state="above_residual_budget" if unqualified else "projected",bias="affine_with_existing",
                           stored_a_dtype=str(stored.dtype),residuals=residual)
                updates[name+".lora_A.weight"]=stored
                updates[name+".diff_b"]=bias
                moved[name+".lora_B.weight"]=keys["b"]
                if alpha is not None:
                    moved[name+".alpha"]=keys["alpha"]
            except ValueError as error:
                row.update(state="incompatible_tensor",reason=str(error))
    report["projection"]={"rank":rank,"condition":conditioning,
                          "fit_points":int(times["grid"].numel()) if need_fit else None,
                          "scope":"sampled_time_manifold_only" if need_fit else "no_affine_change",
                          "stored_prediction_checked":need_fit}
    positive=sum(row.get("state") in {"projected","bias_only_passthrough"} for row in rows)
    failed=bool(diagnostics) or any(row["state"] in {"unmatched","above_residual_budget","incompatible_tensor"} for row in rows)
    report["matched"]=sum(row["state"] not in {"unmatched","incompatible_tensor"} for row in rows)
    report["state"] = ("incompatible" if failed else "ready" if positive and not same else
                       "same_basis" if rows else "no_adaln")
    report["publishable"]=(report["state"]=="ready")
    report["plan_sha256"]=sha256(canonical(report)).hexdigest()
    for file in (adapter,source,target):
        file.check()
    return Projection(adapter,source,target,report,updates,moved)

def _publish_exclusive(temporary,destination):
    # Windows os.rename is no-replace, unlike POSIX rename.
    if os.name=="nt":
        os.rename(temporary,destination)
    else:
        os.link(temporary,destination)


def _output_location(plan,output):
    path=Path(output)
    if path.suffix.lower()!=".safetensors":
        raise ValueError("输出必须是新的 .safetensors 文件")
    parent=path.parent.resolve(strict=True)
    path=parent/path.name
    if path.exists() or path.is_symlink() or path in {f.path for f in (plan.adapter,plan.source,plan.target)}:
        raise FileExistsError(f"不会覆盖任何现有文件：{path}")
    return path


def write_projection(plan,output,expected_plan_sha256):
    """Publish only the qualified plan. Verify the saved payload independently."""
    report=plan.report
    unsigned={key:value for key,value in report.items() if key!="plan_sha256"}
    if (not report["publishable"] or expected_plan_sha256!=report["plan_sha256"]
        or sha256(canonical(unsigned)).hexdigest()!=expected_plan_sha256):
        raise ValueError("未通过预检，或预检指纹已改变；请重跑 dry-run")
    output=_output_location(plan,output)
    source=plan.adapter
    for file in (source,plan.source,plan.target):
        file.check()
    removed={key for row in report["modules"] if row["state"] in {"projected","bias_only_passthrough"}
             for key in row["keys"].values()}
    pass_keys=set(source.tensors)-removed
    if pass_keys & (plan.updates.keys()|plan.moved.keys()) or plan.updates.keys() & plan.moved.keys():
        raise ValueError("AdaLN 转换后的键与原件其余键冲突")
    transfers={**{k:k for k in pass_keys},**plan.moved}
    metadata=dict(source.metadata)
    old_hash=metadata.pop("compatible_main_sha256",None)
    if old_hash:
        metadata["t8_adaln_previous_main_sha256"]=old_hash
    if digest:=report["target_basis"]["checkpoint_sha256"]:
        metadata["compatible_main_sha256"]=digest
    metadata.update(t8_adaln_rebase_schema=SCHEMA,t8_adaln_source_lora_sha256=report["source_lora_sha256"],
                    t8_adaln_source_basis_sha256=report["source_basis"]["basis_sha256"],
                    t8_adaln_target_basis_sha256=report["target_basis"]["basis_sha256"],
                    t8_adaln_plan_sha256=expected_plan_sha256,
                    t8_adaln_validation="sampled_time_manifold_only_not_perceptual")
    header={"__metadata__":metadata}
    offset=0
    for key in sorted(transfers.keys()|plan.updates.keys()):
        if key in transfers:
            item=source.tensors[transfers[key]]
            lo,hi=item["data_offsets"]
            size=hi-lo
            shape,dtype=item["shape"],item["dtype"]
        else:
            tensor=plan.updates[key]
            shape,dtype=list(tensor.shape),FLOATS[tensor.dtype]
            size=tensor.numel()*tensor.element_size()
        header[key]={"dtype":dtype,"shape":shape,"data_offsets":[offset,offset+size]}
        offset+=size
    encoded=canonical(header)
    encoded+=b" "*(-len(encoded)%8)
    hashes={}
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(prefix="adaln-rebase-",suffix=".part",dir=output.parent,delete=False) as dest:
            temporary=Path(dest.name)
            dest.write(struct.pack("<Q",len(encoded)))
            dest.write(encoded)
            with source.path.open("rb") as src:
                for key in header:
                    if key=="__metadata__":
                        continue
                    if key in transfers:
                        hashes[key]=source.copy(src,transfers[key],dest)
                    else:
                        raw=_tensor_bytes(plan.updates[key])
                        dest.write(raw)
                        hashes[key]=sha256(raw).hexdigest()
            dest.flush()
            os.fsync(dest.fileno())
        reopened=SafeSource(temporary)
        if reopened.metadata!=metadata or reopened.tensors!={k:v for k,v in header.items() if k!="__metadata__"}:
            raise ValueError("重开后的 safetensors 头部合同不符")
        with reopened.path.open("rb") as stream:
            for key,digest in hashes.items():
                if reopened.copy(stream,key)!=digest:
                    raise ValueError(f"重开后的张量字节不符：{key}")
        if source.sha()!=report["source_lora_sha256"]:
            raise ValueError("LoRA 原件在执行期间发生变化")
        for base in (plan.source,plan.target):
            base.check()
        output_sha=reopened.sha()
        _publish_exclusive(temporary,output)
        return {**report,"output":str(output),"output_sha256":output_sha,
                "output_bytes":output.stat().st_size,"unchanged_non_adaln_tensors":len(pass_keys),
                "unchanged_non_adaln_sha256":sha256(canonical({k:hashes[k] for k in pass_keys})).hexdigest(),
                "byte_preserved_adaln_tensors":len(plan.moved),"rewritten_adaln_tensors":len(plan.updates),
                "output_reopened":True}
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
