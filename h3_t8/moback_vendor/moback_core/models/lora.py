"""Turbo LoRA merging and double-buffered async per-block DiT offloading (BF16 & FP8)."""

from concurrent.futures import ThreadPoolExecutor

import torch
from safetensors.torch import load_file

_FP8_DTYPES = tuple(
    dt for dt in (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None)) if dt is not None
)


def is_fp8_tensor(tensor) -> bool:
    return bool(_FP8_DTYPES) and tensor.dtype in _FP8_DTYPES


def dequantize_tensor(tensor, scale=None, *, target_dtype=torch.bfloat16):
    """Dequantize an FP8 (or scaled FP8) tensor to target_dtype."""
    if not is_fp8_tensor(tensor):
        return tensor if tensor.dtype == target_dtype else tensor.to(dtype=target_dtype)
    if scale is None:
        return tensor.to(dtype=target_dtype)
    s = scale.to(device=tensor.device, dtype=torch.float32, non_blocking=True)
    return (tensor.to(torch.float32) * s).to(dtype=target_dtype)


def _adapter_pairs(model, path):
    weights = load_file(str(path), device="cpu")
    params = dict(model.named_parameters())
    pairs = []
    used = set()
    for key, down in weights.items():
        if not key.endswith(".lora_down.weight"):
            continue
        base = key.removesuffix(".lora_down.weight")
        upkey = base + ".lora_up.weight"
        up = weights[upkey]
        name = base.removeprefix("diffusion_model.") + ".weight"
        param = params[name]
        if (
            down.ndim != 2
            or up.ndim != 2
            or up.shape[1] != down.shape[0]
            or tuple(param.shape) != (up.shape[0], down.shape[1])
        ):
            raise ValueError("LoRA shape mismatch: " + name)
        alpha_key = base + ".alpha"
        scale = float(weights[alpha_key]) / down.shape[0] if alpha_key in weights else 1.0
        pairs.append((name, down, up, scale))
        used.update((key, upkey))
        if alpha_key in weights:
            used.add(alpha_key)
    if not pairs or used != set(weights):
        raise ValueError("Unconsumed LoRA weights: " + str(set(weights) - used))
    return pairs, len(used)


def _merge_fp32(param, down, up, scale, strength):
    with torch.autocast(device_type=param.device.type, enabled=False):
        delta = up.to(param.device, torch.float32, non_blocking=True) @ down.to(
            param.device, torch.float32, non_blocking=True
        )
        if scale != 1.0:
            delta.mul_(scale)
        if strength != 1.0:
            delta.mul_(strength)
        torch.add(param, delta, out=param)


@torch.no_grad()
def merge_lightx2v(model, path, strength=1.0, merge_dtype="model"):
    if merge_dtype not in ("model", "float32"):
        raise ValueError("Unknown LoRA merge dtype: " + merge_dtype)
    pairs, used = _adapter_pairs(model, path)
    for name, down, up, scale in pairs:
        param = model.get_parameter(name)
        if merge_dtype == "float32":
            _merge_fp32(param, down, up, scale, strength)
        else:
            delta = up.to(param.device, param.dtype) @ down.to(param.device, param.dtype)
            param.add_(delta * scale * strength)
    return dict(
        path=str(path), strength=strength, modules=len(pairs), tensors=used, merge_dtype=merge_dtype
    )


@torch.no_grad()
def prepare_block_offload(model, path, device, *, offload_scales=None):
    """Keep CPU block weights untouched (instant mmap load, BF16 or FP8) and group pinned LoRA adapters."""
    for name, module in model.named_children():
        if name != "blocks":
            module.to(device)
    model.offload_scales = offload_scales
    if path is None:
        model.block_adapters = None
        model.offload_blocks = [block.state_dict() for block in model.blocks]
        return
    pairs, _ = _adapter_pairs(model, path)
    adapters = [[] for _ in model.blocks]
    use_pin = device.type == "cuda"
    for name, down, up, scale in pairs:
        if name.startswith("blocks."):
            _, index, local_name = name.split(".", 2)
            # LoRA weights are tiny (~1% of model) — pinning them makes async H2D free.
            d_f32 = down.to(dtype=torch.float32).contiguous()
            u_f32 = up.to(dtype=torch.float32).contiguous()
            if use_pin:
                try:
                    d_f32 = d_f32.pin_memory()
                    u_f32 = u_f32.pin_memory()
                except RuntimeError:
                    use_pin = False
            adapters[int(index)].append((local_name, d_f32, u_f32, scale))
        else:
            _merge_fp32(model.get_parameter(name), down, up, scale, 1.0)
    model.block_adapters = adapters
    model.offload_blocks = [block.state_dict() for block in model.blocks]


def run_offloaded_block(block, adapters, inputs, *, block_scales=None):
    device = inputs[0].device
    scales = block_scales or {}
    state = {}
    for name, tensor in block.state_dict().items():
        t = tensor.to(device, non_blocking=True)
        if is_fp8_tensor(t):
            t = dequantize_tensor(t, scales.get(name), target_dtype=torch.bfloat16)
        state[name] = t
    if adapters:
        for name, down, up, scale in adapters:
            _merge_fp32(state[name], down, up, scale, 1.0)
    return torch.func.functional_call(block, state, inputs, strict=True)


def run_offloaded_blocks(
    blocks,
    offload_states,
    block_adapters,
    hidden_states,
    modulation,
    context,
    rope_freqs,
    vsa_layout,
    target_slice,
    *,
    offload_scales=None,
):
    """Stream CPU blocks onto GPU using 2-slot static GPU buffers + 2-slot pinned host staging.

    Supports both BF16 and quantized FP8/scaled-FP8 CPU block weights:
    - FP8 weights stay 1-byte/param in CPU RAM and during PCIe DMA, then dequantize to BF16
      on the async copy stream into the static 2-slot GPU compute pool.
    - Zero upfront 28 GB pinning delay and zero per-block GPU allocator fragmentation.
    """
    device = hidden_states.device
    num_blocks = len(blocks)
    last_index = num_blocks - 1
    compute_dtype = hidden_states.dtype

    if device.type != "cuda" or num_blocks == 0:
        for index, block in enumerate(blocks):
            prune_slice = target_slice if index == last_index else None
            scales = offload_scales[index] if offload_scales is not None else {}
            state = {}
            for k, v in offload_states[index].items():
                t = v.to(device, non_blocking=True)
                if is_fp8_tensor(t):
                    t = dequantize_tensor(t, scales.get(k), target_dtype=compute_dtype)
                state[k] = t
            if block_adapters is not None:
                for local_name, down, up, scale in block_adapters[index]:
                    _merge_fp32(state[local_name], down, up, scale, 1.0)
            hidden_states = torch.func.functional_call(
                block,
                state,
                (hidden_states, modulation, context, rope_freqs, vsa_layout, prune_slice),
                strict=True,
            )
            del state
        return hidden_states

    template = offload_states[0]
    fp8_keys = {k for k, v in template.items() if is_fp8_tensor(v)}

    # Compute slots always hold compute_dtype (BF16) for fast cuBLAS/Triton/SDPA kernels.
    gpu_slots = [
        {
            k: torch.empty(v.shape, dtype=(compute_dtype if k in fp8_keys else v.dtype), device=device)
            for k, v in template.items()
        }
        for _ in range(2)
    ]
    # Lightweight FP8 receive buffers (~350 MB per slot for 14B) only allocated for FP8 checkpoints.
    gpu_fp8_slots = (
        [
            {k: torch.empty(template[k].shape, dtype=template[k].dtype, device=device) for k in fp8_keys}
            for _ in range(2)
        ]
        if fp8_keys
        else None
    )
    # Pre-stage tiny FP32 scales on GPU (a few KB total across all 40 blocks).
    gpu_scales = None
    if offload_scales is not None:
        gpu_scales = [
            {k: s.to(device=device, dtype=torch.float32) for k, s in block_s.items()}
            for block_s in offload_scales
        ]

    try:
        host_slots = [
            {k: torch.empty(v.shape, dtype=v.dtype, device="cpu", pin_memory=True) for k, v in template.items()}
            for _ in range(2)
        ]
    except RuntimeError:
        host_slots = None

    copy_stream = torch.cuda.Stream(device=device)
    compute_stream = torch.cuda.current_stream(device=device)
    gpu_ready = [torch.cuda.Event(), torch.cuda.Event()]
    gpu_done = [torch.cuda.Event(), torch.cuda.Event()]
    dma_done = [torch.cuda.Event(), torch.cuda.Event()]

    @torch.inference_mode()
    def _stage_host(block_idx, slot):
        if block_idx >= 2:
            dma_done[slot].synchronize()
        src = offload_states[block_idx]
        dst = host_slots[slot]
        for k, v in src.items():
            dst[k].copy_(v)

    def _enqueue_gpu(block_idx, slot, src_dict):
        with torch.cuda.stream(copy_stream):
            if block_idx >= 2:
                copy_stream.wait_event(gpu_done[slot])
            dst = gpu_slots[slot]
            if fp8_keys:
                fp8_dst = gpu_fp8_slots[slot]
                b_scales = gpu_scales[block_idx] if gpu_scales is not None else {}
                for k, v in src_dict.items():
                    if k in fp8_keys:
                        fp8_dst[k].copy_(v, non_blocking=True)
                    else:
                        dst[k].copy_(v, non_blocking=True)
                dma_done[slot].record(copy_stream)
                for k in fp8_keys:
                    s = b_scales.get(k)
                    if s is not None:
                        dst[k].copy_((fp8_dst[k].to(torch.float32) * s).to(compute_dtype))
                    else:
                        dst[k].copy_(fp8_dst[k].to(compute_dtype))
            else:
                for k, v in src_dict.items():
                    dst[k].copy_(v, non_blocking=True)
                dma_done[slot].record(copy_stream)
            if block_adapters is not None:
                for local_name, down, up, scale in block_adapters[block_idx]:
                    _merge_fp32(dst[local_name], down, up, scale, 1.0)
            gpu_ready[slot].record(copy_stream)

    if host_slots is not None:
        with ThreadPoolExecutor(max_workers=1) as pool:
            _stage_host(0, 0)
            _enqueue_gpu(0, 0, host_slots[0])
            pending_future = pool.submit(_stage_host, 1, 1) if num_blocks > 1 else None

            for index, block in enumerate(blocks):
                slot = index & 1
                next_idx = index + 1
                if next_idx < num_blocks:
                    pending_future.result()
                    next_slot = next_idx & 1
                    _enqueue_gpu(next_idx, next_slot, host_slots[next_slot])
                    if next_idx + 1 < num_blocks:
                        pending_future = pool.submit(_stage_host, next_idx + 1, (next_idx + 1) & 1)
                    else:
                        pending_future = None

                compute_stream.wait_event(gpu_ready[slot])
                prune_slice = target_slice if index == last_index else None
                inputs = (hidden_states, modulation, context, rope_freqs, vsa_layout, prune_slice)
                hidden_states = torch.func.functional_call(block, gpu_slots[slot], inputs, strict=True)
                gpu_done[slot].record(compute_stream)
                del inputs

            compute_stream.wait_stream(copy_stream)
    else:
        _enqueue_gpu(0, 0, offload_states[0])
        for index, block in enumerate(blocks):
            slot = index & 1
            if index + 1 < num_blocks:
                _enqueue_gpu(index + 1, (index + 1) & 1, offload_states[index + 1])
            compute_stream.wait_event(gpu_ready[slot])
            prune_slice = target_slice if index == last_index else None
            inputs = (hidden_states, modulation, context, rope_freqs, vsa_layout, prune_slice)
            hidden_states = torch.func.functional_call(block, gpu_slots[slot], inputs, strict=True)
            gpu_done[slot].record(compute_stream)
            del inputs
        compute_stream.wait_stream(copy_stream)

    del gpu_slots, gpu_fp8_slots, host_slots
    return hidden_states
