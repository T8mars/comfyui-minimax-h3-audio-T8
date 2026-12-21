"""Worker-only experiment: one dynamic QKV weight cast per sparse producer.

Core still owns the order of token slices, LoRA application, normalization,
output type, sinks and kernel. Never reuse a projection result for other rows.
No offload/prefetch concurrency in this benchmark.
"""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack, contextmanager

from .acceleration_one_cast import _eligibility


@contextmanager
def _cast_for_one_attention(layer, counts):
    """Only used inside one call of Core's injected sparse attention function."""
    import torch
    from comfy import ops
    reason = _eligibility(layer)
    method = "forward_comfy_cast_weights"
    if reason != "direct" or method in vars(layer) or not callable(getattr(layer, method, None)):
        counts["pass:" + (reason if reason != "direct" else "custom_cast")] += 1
        yield
        return

    previous = getattr(layer, method)
    cached = None
    with ExitStack() as holding:
        def cast(input, compute_dtype=None, want_requant=False, weight_only_quant=False):
            nonlocal cached
            if (want_requant or weight_only_quant or type(input) is not torch.Tensor
                    or not torch.is_inference_mode_enabled() or compute_dtype != input.dtype):
                counts["delegated"] += 1
                return previous(input, compute_dtype, want_requant=want_requant, weight_only_quant=weight_only_quant)
            identity = (input.device, input.dtype, tuple(input.shape[1:]), id(layer.weight), id(layer.bias),
                        tuple(map(id, layer.weight_function)), tuple(map(id, layer.bias_function)))
            if cached is None:
                # Same call as the module's regular dynamic LoRA dispatch, with
                # offload disabled in this synchronous worker. No new parameter.
                weight, bias = holding.enter_context(ops.CastBiasWeightContext(
                    layer, input, offloadable=False, compute_dtype=compute_dtype, want_requant=False))
                cached = (identity, weight, bias)
                counts["producer_casts"] += 1
                counts["largest_cast_bytes"] = max(counts["largest_cast_bytes"], weight.nbytes)
            elif cached[0] == identity:
                counts["reused_casts"] += 1
            else:
                counts["delegated"] += 1
                return previous(input, compute_dtype, want_requant=False, weight_only_quant=False)
            return layer._forward(input, cached[1], cached[2])

        setattr(layer, method, cast)
        try:
            yield
        finally:
            cached = None
            delattr(layer, method)


@contextmanager
def sparse_producer_session(model):
    """Pre-hook only the selected H3 blocks. No global Core or Kitchen patch."""
    from comfy_extras.nodes_sparse_attention import make_h3_block_patch

    counts = Counter()
    with ExitStack() as hooks:
        def pre(block, args, kwargs):
            attention = kwargs.get("attention")
            if (not callable(attention) or getattr(attention, "__module__", None) != make_h3_block_patch.__module__
                    or getattr(attention, "__qualname__", "") != make_h3_block_patch.__qualname__ + ".<locals>.attention"):
                counts["dense_or_foreign"] += 1
                return
            def wrapped(*a, **k):
                with _cast_for_one_attention(block.attn.qkv_proj, counts):
                    return attention(*a, **k)
            return args, dict(kwargs, attention=wrapped)

        for block in model.get_model_object("diffusion_model").blocks:
            hooks.callback(block.register_forward_pre_hook(pre, with_kwargs=True).remove)
        yield counts
