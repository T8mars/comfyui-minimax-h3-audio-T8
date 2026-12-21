"""Skip a guaranteed rejected fused trial on dynamically patched FC2 in an isolated benchmark.

Core prepares an INT8 weight for linear_input_act. Its conventional LowVramPatch
path dequantizes the weight before applying LoRA. The resulting plain tensor
cannot take the quantized activation path. Core falls through to module.forward,
casting the same weight and applying the same updates again. Request Core's own
module path at the outset, without taking ownership of cast, math or offload.
No change to unpatched, resident, prefetch (VBAR), custom or training paths.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager


def _eligibility(layer):
    import torch
    from comfy import ops, model_management
    from comfy.model_patcher import LowVramPatch
    from comfy.weight_adapter.lora import LoRAAdapter

    if not torch.is_inference_mode_enabled() or model_management.in_training:
        return "not_inference"
    if layer is None or not hasattr(layer, "comfy_force_forward"):
        return "unsupported_module"
    if layer.comfy_force_forward or getattr(layer, "_full_precision_mm", False):
        return "already_direct"
    if (hasattr(layer, "_v") or hasattr(layer, "_prefetch")
            or getattr(layer, "weight_lowvram_function", None) is not None):
        return "alternate_residency"
    if (not isinstance(getattr(layer, "weight", None), ops.QuantizedTensor)
            or getattr(layer, "quant_format", None) != "int8_tensorwise"):
        return "not_int8"
    if (type(layer).__module__ != ops.__name__ or "forward" in vars(layer)
            or getattr(layer, "bias_function", None)):
        return "foreign_dispatch"
    functions = getattr(layer, "weight_function", ())
    if not functions:
        return "no_dynamic_patch"
    for fn in functions:
        if type(fn) is not LowVramPatch or fn.prepared_patches is not None:
            return "custom_patch"
        patches = fn.patches.get(fn.key, ())
        if not patches:
            return "empty_patch"
        for item in patches:
            if (len(item) != 5 or type(item[1]) is not LoRAAdapter or item[3] is not None
                    or item[4] is not None or len(item[1].weights) != 6
                    or any(t is not None for t in item[1].weights[3:])):
                return "alternate_patch"
    return "direct"


@contextmanager
def one_cast_session(patcher):
    """Local worker lifetime, after actual placement. Restore inherited attributes on all exits."""
    from comfy.patcher_extension import CallbacksMP
    previous = []
    counts = Counter()
    report = dict(scans=0, layers={}, scope="eligible_fc2_not_a_kernel_counter")
    key = "t21.one_cast." + str(id(report))

    def restore(*_):
        while previous:
            layer, owned, value = previous.pop()
            if owned:
                layer.comfy_force_forward = value
            else:
                del layer.comfy_force_forward

    def prepare(active):
        restore()
        diffusion = active.get_model_object("diffusion_model")
        report["scans"] += 1
        try:
            for block in getattr(diffusion, "blocks", ()):
                layer = getattr(getattr(block, "mlp", None), "fc2", None)
                reason = _eligibility(layer)
                counts[reason] += 1
                if reason == "direct":
                    previous.append((layer, "comfy_force_forward" in vars(layer), layer.comfy_force_forward))
                    layer.comfy_force_forward = True
            report["layers"] = dict(counts)
        except BaseException:
            restore()
            raise

    patcher.add_callback_with_key(CallbacksMP.ON_PRE_RUN, key, prepare)
    try:
        patcher.add_callback_with_key(CallbacksMP.ON_CLEANUP, key, restore)
        try:
            yield report
        finally:
            patcher.remove_callbacks_with_key(CallbacksMP.ON_CLEANUP, key)
    finally:
        restore()
        patcher.remove_callbacks_with_key(CallbacksMP.ON_PRE_RUN, key)
