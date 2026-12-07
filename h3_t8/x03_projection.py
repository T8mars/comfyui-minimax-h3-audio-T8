"""X03 candidate: authentic H3 video token presentation and explicit projection schemas."""
from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
import torch
from safetensors import safe_open


@dataclass(frozen=True)
class Projection:
    layout: str
    accepts_visual_tokens: bool
    taps: tuple[int,...]
    input_width: int
    per_tap_width: int
    tensors: dict
    metadata: dict

    def apply(self, hidden):
        if torch.is_tensor(hidden):
            blocks=(hidden,) if hidden.ndim==3 else tuple(hidden.unbind(dim=1)) if hidden.ndim==4 else ()
        else:
            blocks=tuple(hidden)
        if len(blocks)!=len(self.taps):
            raise ValueError(f"Projection requires {len(self.taps)} explicit hidden layers, received {len(blocks)}")
        if not blocks or blocks[0].ndim!=3 or blocks[0].shape[-2]<1:
            raise ValueError("H3 projection needs a nonempty [B,T,C] donor hidden state")
        if any(x.shape!=blocks[0].shape or x.shape[-1]!=self.per_tap_width or x.device!=blocks[0].device
               for x in blocks):
            raise ValueError(f"Projection requires {self.per_tap_width} channels per tap on one device")
        h=torch.cat([x.float() for x in blocks],dim=-1)
        if not bool(torch.isfinite(h).all()):
            raise ValueError("A donor hidden state contains NaN/Inf")
        weights={k:v.to(device=h.device,dtype=torch.float32) for k,v in self.tensors.items()}
        if self.layout=="clipproj":
            x=(h-weights["mean_in"])/weights["std_in"]
            rows=(x@weights["W"])*weights["std_out"]+weights["mean_out"]
        else:
            rows=((h-weights["donor_mean"])@weights["R"])*weights["scale"]+weights["target_mean"]
        rows=torch.cat([weights["sink_out"].expand(rows.shape[0],1,5120),rows[:,1:]],dim=1)
        if not bool(torch.isfinite(rows).all()):
            raise ValueError("H3 projected condition contains NaN/Inf")
        return rows

def read_projection(path):
    path=Path(path)
    if path.suffix.lower()!=".safetensors":
        raise ValueError("Use a safely loadable .safetensors projection")
    with safe_open(str(path),framework="pt",device="cpu") as f:
        meta=f.metadata() or {}
        known=set(f.keys())
        if {"W","mean_in","std_in","mean_out","std_out","sink_out"}<=known:
            wanted={"W","mean_in","std_in","mean_out","std_out","sink_out"}
            if known!=wanted:
                raise ValueError("This linear ClipProj route does not implement the supplied extra projection layers")
            layout,vision="clipproj",True
            taps=(int(meta["tap"]),)
            full=f.get_slice("W").get_shape()[0]
            shapes={"W":[full,5120],"mean_in":[full],"std_in":[full],"mean_out":[5120],"std_out":[5120],"sink_out":[5120]}
        elif {"R","donor_mean","target_mean","scale","sink_out"}==known:
            layout,vision="platos_key_text",False
            wanted=known
            taps=tuple(json.loads(meta["donor_layers"])) if "donor_layers" in meta else (int(meta["donor_layer"]),)
            full=f.get_slice("R").get_shape()[0]
            shapes={"R":[full,5120],"donor_mean":[full],"target_mean":[5120],"scale":[1],"sink_out":[5120]}
        else:
            raise ValueError("Projection tensors do not satisfy a known H3 video layout (linear ClipProj or folded Plato ridge)")
        if full<=0 or not taps or full%len(taps) or len(set(taps))!=len(taps) or any(type(x) is not int or x<0 for x in taps):
            raise ValueError("The projection contains inconsistent declared taps/width")
        for name,s in shapes.items():
            if f.get_slice(name).get_shape()!=s:
                raise ValueError(f"H3 projection expects {name} shape {s}; got {f.get_slice(name).get_shape()}")
        q={k:f.get_tensor(k) for k in wanted}
    if any(not v.dtype.is_floating_point or not bool(torch.isfinite(v).all()) for v in q.values()):
        raise ValueError("Projection tensors must be finite floating-point data")
    if layout=="clipproj" and (bool((q["std_in"]<=0).any()) or bool((q["std_out"]<=0).any())):
        raise ValueError("ClipProj scales must be positive")
    if layout=="platos_key_text" and bool((q["scale"]==0).any()):
        raise ValueError("Plato's Key scale must be nonzero")
    if "d_donor" in meta and int(meta["d_donor"])!=full//len(taps):
        raise ValueError("Declared donor width does not satisfy the key tensor")
    return Projection(layout,vision,taps,full,full//len(taps),q,meta)


class H3Presentation:
    """Use Core's exact video tokenizer. The donor selects the dict key, not token IDs."""
    def __init__(self):
        from comfy.text_encoders.minimax import MiniMaxH3Tokenizer
        self.tokenizer=MiniMaxH3Tokenizer()
    def tokenize(self, text, *, donor_key, spec, vocab_rows, images=(), minimax_ref_items=None,
                 return_word_ids=False, **kwargs):
        if not spec.accepts_visual_tokens and (images or any(x.get("type") in ("image","video") for x in (minimax_ref_items or ()))):
            raise ValueError("This Plato key was fitted for text only and cannot certify image/video token projection")
        front=self.tokenizer.tokenize_with_weights(text,images=list(images),minimax_ref_items=minimax_ref_items,
                  return_word_ids=return_word_ids,**kwargs)
        (entries,)=front.values()
        for row in entries:
            for item in row:
                token=item[0]
                if isinstance(token,int) and not 0<=token<vocab_rows:
                    raise ValueError(f"Native H3 token ID {token} is outside donor embedding table ({vocab_rows} rows)")
        return {donor_key:entries}
