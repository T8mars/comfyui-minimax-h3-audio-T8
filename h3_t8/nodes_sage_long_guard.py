"""Opt-in, MODEL-local KJ H3 SageAttention long-stride protection.

No imports or changes to KJNodes/SageAttention on plugin startup. KJ keeps
the actual forward/quantizers, norm, RoPE, QK algorithm and attention kernel.
Only the selected MODEL's copies of two Python call sites are redirected.
"""
from __future__ import annotations

import json
import logging
import re
from types import FunctionType, MethodType

from comfy_api.latest import io

NODE_ID = "MiniMaxH3SageLongGuardT8"
_PATH = re.compile(r"diffusion_model\.blocks\.\d+\.attn\.forward")
_LIMIT = 1 << 32  # unsigned ELEMENT offset from data_ptr(), not bytes or storage_offset
_TILE_BYTES = 192 << 20  # scratch target per input, not a sequence/model/VRAM limit
_LOG = logging.getLogger(__name__)


def _risk(t):
    # data_ptr already points to the first element of this view. No GPU sync.
    return t.numel() != 0 and sum((n - 1) * stride for n, stride in zip(t.shape, t.stride())) >= _LIMIT


def _group_size(t):
    # One item is one complete head of one packed KJ sequence.
    elements = t.shape[1] * t.shape[3]
    if elements >= _LIMIT:
        raise RuntimeError("A single Sage head exceeds the uint32 element span even after compaction.")
    return max(1, _TILE_BYTES // (elements * t.element_size()))


def _collect(heads, group, operation, axes):
    """Write each group directly to its final slot; never concatenate all copies."""
    if group >= heads:
        return operation(0, heads)
    buffers = None
    for start in range(0, heads, group):
        stop = min(start + group, heads)
        parts = operation(start, stop)
        if len(parts) != len(axes):
            raise RuntimeError("Unexpected Sage quantizer result arity")
        if buffers is None:
            buffers = []
            for t, axis in zip(parts, axes):
                if t is None:
                    buffers.append(None)
                else:
                    shape = list(t.shape)
                    shape[axis] = heads
                    buffers.append(t.new_empty(shape))
        for target, t, axis in zip(buffers, parts, axes):
            if t is None and target is None:
                continue
            if t is None or target is None:
                raise RuntimeError("Inconsistent Sage quantizer outputs between head groups")
            dst = target.narrow(axis, start, stop - start)
            if dst.shape != t.shape or dst.dtype != t.dtype or dst.device != t.device:
                raise RuntimeError("Incompatible Sage quantizer head layout")
            dst.copy_(t)
        del parts, t
    return tuple(buffers)


def _dense(t):
    if not _risk(t):
        return t
    if t.numel() > _LIMIT:
        raise RuntimeError("Sage input is not uint32-addressable even when contiguous; split the head group.")
    return t.contiguous()


def _local_quantizer(original, *, qk):
    announced = False

    def notify(tensor):
        nonlocal announced
        if not announced:
            _LOG.info("[T8 Sage Guard] %s long stride detected: shape=%s, stride=%s; "
                      "packing independent heads, preserving all sequence rows.",
                      "Q/K" if qk else "V", tuple(tensor.shape), tuple(tensor.stride()))
            if tensor.numel() >= 1 << 31:
                _LOG.warning("[T8 Sage Guard] Compact tensor reaches signed 32-bit range; "
                             "other attention kernels may still need smaller head groups.")
            announced = True

    def value(v, *args, **kw):
        if not _risk(v):
            return original(v, *args, **kw)
        notify(v)
        if args or kw.get("tensor_layout") != "NHD" or v.ndim != 4 or v.shape[0] != 1:
            return original(_dense(v), *args, **kw)

        def one(a, b):
            return original(v[:, :, a:b].contiguous(), **kw)

        # NHD FP8: [B,D,H,padded_S], scales/optional mean: [B,H,D].
        return _collect(v.shape[2], _group_size(v), one, (2, 1, 1))

    def query_key(q, k, *args, **kw):
        q_risk, k_risk = _risk(q), _risk(k)
        if not (q_risk or k_risk):
            return original(q, k, *args, **kw)
        notify(q if q_risk else k)
        km = kw.get("km")
        if (args or kw.get("tensor_layout") != "NHD" or q.ndim != 4 or q.shape[0] != 1
                or q.shape != k.shape or (km is not None and
                (km.ndim not in (3, 4) or km.shape[-2:] != k.shape[-2:]))):
            return original(_dense(q), _dense(k), *args, **kw)

        def one(a, b):
            opts = kw if km is None else {**kw, "km": km[..., a:b, :].contiguous()}
            return original(q[:, :, a:b].contiguous(), k[:, :, a:b].contiguous(), **opts)

        # [B,S,H,D] int8 + [B,H,blocks] scales, once each for Q and K.
        return _collect(q.shape[2], min(_group_size(q), _group_size(k)), one, (2, 1, 2, 1))

    return query_key if qk else value


def _scoped(function, **overrides):
    # Model-local function globals, like T8's relay_kj_memory adapter. Do not
    # write to __globals__, torch.ops, _fused, sys.modules or any class.
    local = FunctionType(function.__code__, {**function.__globals__, **overrides},
                         function.__name__, function.__defaults__, function.__closure__)
    local.__kwdefaults__ = function.__kwdefaults__
    return local


def _bind(fn):
    kernel_name = "_sageattn_int8_fp8_nhd"
    kernel = fn.__globals__.get(kernel_name)
    if (fn.__name__ != "minimax_sageattn_forward" or kernel_name not in fn.__code__.co_names
            or not isinstance(kernel, FunctionType)):
        return None, "not_raw_kj_h3"
    symbols = kernel.__globals__
    archs = symbols.get("_cuda_archs")
    arch = archs[0] if isinstance(archs, (tuple, list)) and archs else None
    # These are the paths used by KJ. A different arch or a different
    # implementation is left to its owner; never enable another backend.
    if arch not in ("sm89", "sm90", "sm120", "sm121"):
        return None, "no_targeted_branch"
    funcs = {"per_channel_fp8": False}
    if arch in ("sm120", "sm121"):
        funcs["per_warp_int8_cuda"] = True
    hooks = {}
    for name, qk in funcs.items():
        original = symbols.get(name)
        if name not in kernel.__code__.co_names or not callable(original):
            return None, "unrecognized_quantizer"
        ops = getattr(original, "__globals__", {}).get("_fused")
        if any(getattr(getattr(ops, op, None), "_t8_h3_sage_fix", False)
               for op in ("transpose_pad_permute_cuda", "quant_per_warp_int8_cuda",
                          "quant_per_block_int8_cuda", "quant_per_block_int8_fuse_sub_mean_cuda")):
            return None, "external_process_patch"
        hooks[name] = _local_quantizer(original, qk=qk)
    target = _scoped(fn, **{kernel_name: _scoped(kernel, **hooks)})

    def guarded(self, *args, **kwargs):
        return target(self, *args, **kwargs)

    # A new owner, deliberately not impersonating an audited raw KJ method.
    guarded._t8_sage_long_guard = NODE_ID
    guarded._t8_sage_branch = str(arch)
    return guarded, str(arch)


def protect_model(model, enabled=True):
    report = {"node": NODE_ID, "status": "disabled", "attached": 0, "already_attached": 0,
              "skipped": {}, "branches": [], "scope": "selected_model_only",
              "runtime_trigger": "unknown_until_sampling"}
    if not enabled:
        return model, report
    updates, factories = {}, {}
    for path, method in getattr(model, "object_patches", {}).items():
        if not isinstance(path, str) or not _PATH.fullmatch(path):
            continue
        if not isinstance(method, MethodType) or not isinstance(method.__func__, FunctionType):
            reason = "not_raw_kj_h3"
        else:
            fn = method.__func__
            if getattr(fn, "_t8_sage_long_guard", None) == NODE_ID:
                report["already_attached"] += 1
                branch = getattr(fn, "_t8_sage_branch", "unknown")
                if branch not in report["branches"]:
                    report["branches"].append(branch)
                continue
            if fn not in factories:
                factories[fn] = _bind(fn)
            guarded, reason = factories[fn]
            if guarded is not None:
                updates[path] = MethodType(guarded, method.__self__)
                if reason not in report["branches"]:
                    report["branches"].append(reason)
                continue
        report["skipped"][reason] = report["skipped"].get(reason, 0) + 1
    if updates:
        clone = model.clone()
        if clone is model or clone.object_patches is model.object_patches:
            raise RuntimeError("Sage Guard needs a MODEL clone with an independent object_patches mapping.")
        for path, method in updates.items():
            clone.add_object_patch(path, method)
        report["attached"] = len(updates)
        report["status"] = "partial" if report["skipped"] else "armed"
        model = clone
    elif report["already_attached"]:
        report["status"] = "partial" if report["skipped"] else "already_armed"
    else:
        report["status"] = "passthrough"
        if not report["skipped"]:
            report["skipped"]["no_kj_h3_forward"] = 1
    if report["skipped"]:
        _LOG.warning("[T8 Sage Guard] Preserved untouched paths: %s. Connect immediately after "
                     "KJ MiniMax H3 Memory Efficient Sage; no global patch was installed.", report["skipped"])
    return model, report


class MiniMaxH3SageLongGuardT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=NODE_ID, display_name="H3 Sage · 长视频防灰 (T8)",
            category="T8/MiniMax H3/Attention", is_experimental=True,
            description="接在 KJ 的 MiniMax H3 Memory Efficient Sage 后。仅保护本分支，按实际张量跨度触发。"
                        "不安装 Sage、不替换注意力；无匹配补丁时原样通过。"
                        "报告只说明挂载状态，实际触发请看日志 [T8 Sage Guard]。",
            inputs=[io.Model.Input("model"), io.Boolean.Input("enabled", default=True,
                    tooltip="开启自动检测；关闭则原样传递输入，不移除上游补丁。")],
            outputs=[io.Model.Output(display_name="model"), io.String.Output("report_json")],
        )

    @classmethod
    def execute(cls, model, enabled=True):
        selected, report = protect_model(model, enabled)
        return io.NodeOutput(selected, json.dumps(report, ensure_ascii=False, sort_keys=True))


NODES = [MiniMaxH3SageLongGuardT8]
