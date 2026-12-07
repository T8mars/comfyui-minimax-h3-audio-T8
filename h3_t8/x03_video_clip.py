"""Bind H3 video projection without mutating a donor CLIP or any shared class.

Only the underlying encode call uses scoped taps/vision presentation. An
in-tree CLIP clone still owns memory loading, keyframed hooks and LoRAs.
"""
from __future__ import annotations

from contextlib import contextmanager
import threading
import weakref
import torch

from .x03_projection import H3Presentation
from comfy.text_encoders.minimax import process_video_block, token_tags_from_embeds_info

_ABSENT=object()
_LOCKS=weakref.WeakKeyDictionary()
_LOCKS_GUARD=threading.Lock()


@contextmanager
def scope_attr(obj,key,value):
    previous=vars(obj).get(key,_ABSENT)
    setattr(obj,key,value)
    try:
        yield
    finally:
        if previous is _ABSENT:
            delattr(obj,key)
        else:
            setattr(obj,key,previous)


def get_submodel(stage):
    # Calling convention, not an allowlist of donor names or upstream classes.
    key=getattr(stage,"clip",None)
    sub=getattr(stage,key,None) if isinstance(key,str) else None
    transform=getattr(sub,"transformer",None)
    get=getattr(transform,"get_input_embeddings",None)
    if sub is None or not callable(get) or not callable(getattr(sub,"encode_token_weights",None)):
        raise ValueError("Expected one CLIP text model with an inspectable input embedding table and selectable hidden layers")
    embeddings=get().weight
    if len(embeddings.shape)!=2:
        raise ValueError("The donor input embedding table must be [vocabulary,width]")
    n=getattr(sub,"num_layers",None)
    if type(n) is not int or n<=0:
        raise ValueError("The donor does not expose its actual hidden-layer count")
    return key,sub,transform,int(embeddings.shape[0]),int(embeddings.shape[1]),n


def _images(rows):
    return any(isinstance(x[0],dict) and x[0].get("type")=="image" for row in rows for x in row)


@contextmanager
def _vision_runtime(transform,needs_images):
    if not needs_images:
        yield
        return
    visual=getattr(transform,"visual",None)
    preprocess=getattr(transform,"preprocess_embed",None)
    if visual is None or not callable(preprocess):
        raise ValueError("The selected donor has no image-token consumer")
    def frame_pair(embed,device):
        if embed.get("type")=="image" and embed.get("minimax_video_block",False):
            patches,grid=process_video_block(embed["data"])
            m,ds=visual(patches.to(device,dtype=torch.float32),grid)
            return m,{"grid":grid,"deepstack":ds}
        return preprocess(embed,device)
    with scope_attr(transform,"preprocess_embed",frame_pair):
        # The currently tested Core can send already-dequantized positional
        # weights down its int8-only embedding backend in paged mode.
        pos=getattr(visual,"pos_embed",None)
        if getattr(pos,"quant_format",None)!="int8_tensorwise":
            yield
            return
        original=pos.forward_comfy_cast_weights

        def precise_pos_retry(*args,**kwargs):
            try:
                return original(*args,**kwargs)
            except Exception as exc:
                message=str(exc)
                if (type(exc).__name__!="NoCapableBackendError"
                    or "dequantize_int8_embedding" not in message
                    or "bfloat16" not in message):
                    raise
                with scope_attr(pos,"quant_format",None):
                    return original(*args,**kwargs)
        with scope_attr(pos,"forward_comfy_cast_weights",precise_pos_retry):
            yield


class _Stage:
    def __init__(self,source,spec):
        self._source=source
        self.spec=spec
        self.key,self.sub,self.transform,self.vocab,self.width,n=get_submodel(source)
        if self.width!=spec.per_tap_width:
            raise ValueError(f"Donor width {self.width} does not satisfy {spec.per_tap_width}-wide projection taps")
        if max(spec.taps)>n:
            raise ValueError(f"Projection requests layer tap {max(spec.taps)} but the donor has only {n} layers")
        with _LOCKS_GUARD:
            self._lock=_LOCKS.setdefault(self.sub,threading.RLock())
        self.reset_clip_options()

    def __getattr__(self,name):
        return getattr(self._source,name)

    def reset_clip_options(self):
        self._options={}

    def set_clip_options(self,options):
        self._options.update(options)

    def encode_token_weights(self,tokens):
        pairs=tokens[self.key]
        images=_images(pairs)
        if images and not self.spec.accepts_visual_tokens:
            raise ValueError("This text-only Plato key has no calibrated image rows")
        taps=sorted(self.spec.taps)
        with self._lock:
            trace=[]
            orig=self.transform.forward
            def capture(*a,**kw):
                trace.append(list(kw.get("embeds_info",[])))
                return orig(*a,**kw)
            with (scope_attr(self.sub,"layer",taps),
                  scope_attr(self.sub,"layer_idx",None),
                  scope_attr(self.sub,"layer_norm_hidden_state",False),
                  scope_attr(self.sub,"execution_device",self._options.get("execution_device")),
                  scope_attr(self.transform,"forward",capture),
                  _vision_runtime(self.transform,images)):
                encoded=self.sub.encode_token_weights(pairs)
            feats,pooled=encoded[:2]
            if feats.ndim!=4 or feats.shape[1]!=len(taps):
                raise ValueError(f"The actual donor did not return requested hidden taps {taps}, got {tuple(feats.shape)}")
            projected=self.spec.apply(tuple(feats[:,taps.index(k)] for k in self.spec.taps))
            if images and len(trace)!=1:
                raise ValueError("Cannot bind image modality tags: the actual donor did not report exactly one expanded vision layout")
            tags=token_tags_from_embeds_info(projected.shape[1],trace[0] if trace else []).cpu()
            if images and not bool((tags==0).any()):
                raise ValueError("An image was supplied but the donor returned no expanded vision tokens")
            if not images and not bool((tags==1).all()):
                raise ValueError("Unexpected visual spans in a text-only input")
            extra=dict(encoded[2]) if len(encoded)>2 and isinstance(encoded[2],dict) else {}
            extra["minimax_token_tags"]=tags
            return projected,pooled,extra


class H3ProjectedClip:
    """CLIP-compatible clone with a local condition-stage proxy."""
    def __init__(self,clip,spec,presentation=None):
        self._clip=clip.clone()
        self._source=self._clip.cond_stage_model
        self._stage=_Stage(self._source,spec)
        self._clip.cond_stage_model=self._stage
        self._front=presentation if presentation is not None else H3Presentation()
        self._spec=spec

    def __getattr__(self,name):
        return getattr(self._clip,name)

    def tokenize(self,text,return_word_ids=False,images=(),minimax_ref_items=None,**kw):
        return self._front.tokenize(text,donor_key=self._stage.key,spec=self._spec,vocab_rows=self._stage.vocab,
                   images=images,minimax_ref_items=minimax_ref_items,return_word_ids=return_word_ids,**kw)

    def clone(self,*a,**kw):
        copy=self._clip.clone(*a,**kw)
        copy.cond_stage_model=self._source
        return type(self)(copy,self._spec,self._front)

    def encode(self,text):
        return self._clip.encode_from_tokens(self.tokenize(text))
