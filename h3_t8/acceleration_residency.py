"""Observe and optionally cap the *one* benchmark patcher's Core load request.

Independent-process experiment. Not a product memory policy. A cap is a
ceiling, not a guarantee that two loads place the same weights. Only compare
recorded placements after the fact.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import hashlib
import json


def placement(patcher):
    rows = []
    diffusion = patcher.get_model_object("diffusion_model")
    for path, layer in diffusion.named_modules():
        for name, param in layer.named_parameters(recurse=False):
            callbacks = getattr(layer, name + "_function", None) or ()
            kinds = tuple(type(fn).__qualname__ for fn in callbacks) if isinstance(callbacks, (list,tuple)) else ("other",)
            rows.append((path, name, type(param).__qualname__, str(param.device), str(param.dtype),
                         tuple(param.shape), kinds, bool(getattr(layer, "comfy_cast_weights", False))))
    if not rows:
        raise ValueError("No weights to identify")
    signature = hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
    return dict(placement_sha256=signature, loaded_weight_bytes=patcher.loaded_size(),
                lowvram_patch_counter=patcher.lowvram_patch_counter(),
                callback_parameters=sum(bool(row[6]) for row in rows),
                parameter_devices=dict(Counter(row[3] for row in rows)))


@contextmanager
def observe_placement(model, cap_mib=0):
    from comfy.patcher_extension import CallbacksMP
    if type(cap_mib) is not int or cap_mib < 0:
        raise ValueError("Expected nonnegative integer MiB")
    result = {"limit_mib":cap_mib, "placements":[], "load_requests":[]}
    key = "t21.bench." + str(id(result))
    instance = vars(model)
    had_local = "partially_load" in instance
    previous = instance.get("partially_load")
    original = model.partially_load

    def pre_run(patcher):
        result["placements"].append(placement(patcher))

    def capped(device_to, extra_memory=0, force_patch_weights=False):
        remaining = max(.1, cap_mib * 2**20 - model.loaded_size())
        request = min(remaining, extra_memory)
        result["load_requests"].append({"offered_bytes": extra_memory, "requested_bytes": request})
        return original(device_to, extra_memory=request, force_patch_weights=force_patch_weights)

    model.add_callback_with_key(CallbacksMP.ON_PRE_RUN, key, pre_run)
    try:
        if cap_mib:
            model.partially_load = capped
        yield result
    finally:
        if cap_mib:
            if had_local:
                model.partially_load = previous
            else:
                del model.partially_load
        model.remove_callbacks_with_key(CallbacksMP.ON_PRE_RUN, key)
