"""Load Turbo experts (sharded BF16 or single-file BF16/FP8), query conditioner, and Wan VAE."""

import json
from pathlib import Path

import torch
from accelerate import cpu_offload, init_empty_weights
from safetensors import safe_open
from safetensors.torch import load_file

from .lora import (
    dequantize_tensor,
    is_fp8_tensor,
    merge_lightx2v,
    prepare_block_offload,
)
from .query import Qwen3VLQueryConditioner, Qwen3VLQueryConditionerConfig
from .transformer import MoBackTransformer, WanT2VTransformer
from .vae import AutoencoderKLWan

DEFAULT_MOBACK_CONFIG = {
    "model_type": "t2v",
    "patch_size": [1, 2, 2],
    "dim": 5120,
    "ffn_dim": 13824,
    "freq_dim": 256,
    "in_dim": 16,
    "out_dim": 16,
    "num_heads": 40,
    "num_layers": 40,
    "text_dim": 4096,
    "text_len": 512,
    "eps": 1e-6,
    "window_size": [-1, -1],
    "qk_norm": True,
    "cross_attn_norm": True,
    "vsa_sparsity": 0.9,
}

_STRIP_PREFIXES = ("model.diffusion_model.", "diffusion_model.")


def _normalize_dit_key(key: str) -> str:
    for prefix in _STRIP_PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def read_safetensors_metadata(path: Path) -> dict[str, str]:
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        return dict(handle.metadata() or {})


def read_expert_config(path: Path) -> dict:
    """Resolve DiT config from a sharded directory or a single-file .safetensors checkpoint."""
    path = Path(path)
    if path.is_dir():
        cfg = path / "config.json"
        if cfg.is_file():
            return json.loads(cfg.read_text())
        raise FileNotFoundError(f"Missing config.json in expert directory: {path}")

    if path.is_file() and path.suffix == ".safetensors":
        meta = read_safetensors_metadata(path)
        if "moback_config" in meta:
            return json.loads(meta["moback_config"])
        for sibling in (path.with_suffix(".json"), path.parent / "config.json"):
            if sibling.is_file():
                data = json.loads(sibling.read_text())
                if "dim" in data and "num_layers" in data:
                    return data
        return dict(DEFAULT_MOBACK_CONFIG)

    raise FileNotFoundError(f"Unsupported expert path: {path}")


def _find_single_file_expert(model_dir: Path, branch: str) -> Path | None:
    """Find a pre-merged single-file expert checkpoint for 'high' or 'low' inside model_dir."""
    candidates = [
        model_dir / f"{branch}_noise_model.safetensors",
        *sorted(model_dir.glob(f"moback*_{branch}_*.safetensors")),
        *sorted(model_dir.glob(f"*{branch}_noise*.safetensors")),
    ]
    for path in candidates:
        if path.is_file() and "lora" not in path.name.lower() and "adapter" not in path.name.lower():
            return path
    return None


def resolve_turbo_experts(model_dir: Path, lora_dir: Path | None = None):
    """Resolve (high_expert, low_expert, high_lora, low_lora) for sharded or single-file layouts."""
    model_dir = Path(model_dir)
    high_dir = model_dir / "high_noise_model"
    low_dir = model_dir / "low_noise_model"
    high_file = _find_single_file_expert(model_dir, "high")
    low_file = _find_single_file_expert(model_dir, "low")

    if high_dir.is_dir() and low_dir.is_dir():
        high_path, low_path = high_dir, low_dir
        effective_lora_dir = Path(lora_dir) if lora_dir is not None else (model_dir / "adapters")
        high_lora = effective_lora_dir / "high_noise_model.safetensors"
        low_lora = effective_lora_dir / "low_noise_model.safetensors"
        return high_path, low_path, high_lora, low_lora

    if high_file is not None and low_file is not None:
        high_meta = read_safetensors_metadata(high_file)
        low_meta = read_safetensors_metadata(low_file)
        high_merged = high_meta.get("merged_lora", "").lower() == "true"
        low_merged = low_meta.get("merged_lora", "").lower() == "true"
        if lora_dir is not None:
            ld = Path(lora_dir)
            high_lora = None if high_merged else (ld / "high_noise_model.safetensors")
            low_lora = None if low_merged else (ld / "low_noise_model.safetensors")
        else:
            high_lora = None
            low_lora = None
        return high_file, low_file, high_lora, low_lora

    raise FileNotFoundError(
        f"Could not find sharded high_noise_model/ & low_noise_model/ directories or "
        f"single-file high/low .safetensors checkpoints inside {model_dir}"
    )


def _place_query_model(model, device, *, low_vram=False):
    if not low_vram:
        return model.to(device=device)

    # Place the small modules (and optional vision tower) first. The decoder blocks must
    # never all visit CUDA together, including during initial placement.
    decoder = model.backbone.language_model.get_base_model()
    layers = decoder.layers
    decoder.layers = torch.nn.ModuleList()
    model.to(device=device)
    decoder.layers = layers
    for layer in layers:
        cpu_offload(layer, device, preload_module_classes=[type(layer).__name__])
    return model


def load_query(args, device):
    model_dir = Path(args.model)
    contract = json.loads((model_dir / "query_contract.json").read_text())
    if contract["conditioning_mode"] != "query":
        raise ValueError("Expected a MoBack-Turbo model with query conditioning")
    config = dict(
        contract["query_config"],
        base_model_path=str(args.qwen),
        load_visual_backbone=True,
        attention_implementation="sdpa",
    )
    model = Qwen3VLQueryConditioner(
        Qwen3VLQueryConditionerConfig.from_dict(config), device="cpu", torch_dtype=torch.bfloat16
    )
    model.load_query_weights(load_file(str(model_dir / "query_ema.safetensors")))
    model.eval().requires_grad_(False)
    return _place_query_model(model, device, low_vram=getattr(args, "low_vram", False))


def resolve_t2v_conditioner(directory):
    """Locate the config dict and weights path inside a Stage-1 KD or Query conditioner directory."""
    directory = Path(directory)
    if (directory / "query_contract.json").is_file():
        contract = json.loads((directory / "query_contract.json").read_text())
        if contract.get("conditioning_mode") != "query":
            raise ValueError("Expected a query conditioner contract")
        config = contract["query_config"]
        for name in ("query_conditioner.safetensors", "query_ema.safetensors"):
            candidate = directory / name
            if candidate.is_file():
                return config, candidate
        raise FileNotFoundError(
            f"No query_conditioner.safetensors or query_ema.safetensors found in {directory}"
        )
    cond_cfg = directory / "conditioner" / "conditioner_config.json"
    if cond_cfg.is_file():
        config = json.loads(cond_cfg.read_text())
        for candidate in (
            directory / "conditioner" / "conditioner.safetensors",
            directory / "ema.safetensors",
        ):
            if candidate.is_file():
                return config, candidate
        raise FileNotFoundError(f"No conditioner weights found in {directory}")
    raise FileNotFoundError(
        f"Expected query_contract.json or conditioner/conditioner_config.json in {directory}"
    )


def load_t2v_conditioner(conditioner_dir, qwen_path, device, *, low_vram=False):
    """Load the Stage-1 KD Qwen3-VL text-to-video conditioner without the vision tower."""
    raw_config, weights_path = resolve_t2v_conditioner(conditioner_dir)
    config = dict(
        raw_config,
        base_model_path=str(qwen_path),
        load_visual_backbone=False,
        attention_implementation="sdpa",
    )
    model = Qwen3VLQueryConditioner(
        Qwen3VLQueryConditionerConfig.from_dict(config), device="cpu", torch_dtype=torch.bfloat16
    )
    model.load_query_weights(load_file(str(weights_path)))
    model.eval().requires_grad_(False)
    return _place_query_model(model, device, low_vram=low_vram)


def _load_sharded_bf16(directory, model, device, *, offload=False):
    directory = Path(directory)
    index = directory / "diffusion_pytorch_model.safetensors.index.json"
    files = (
        sorted(set(json.loads(index.read_text())["weight_map"].values()))
        if index.is_file()
        else ["diffusion_pytorch_model.safetensors"]
    )
    target_device = "cpu" if offload else str(device)
    state = {}
    for filename in files:
        shard = load_file(str(directory / filename), device=target_device)
        for key, value in shard.items():
            norm_key = _normalize_dit_key(key)
            state[norm_key] = value if value.dtype == torch.bfloat16 else value.to(dtype=torch.bfloat16)
        del shard
    model.load_state_dict(state, assign=True, strict=True)
    del state
    model.eval().requires_grad_(False)


def _load_single_file_expert(path: Path, model, device, *, offload=False):
    """Load a single-file BF16 / FP8 / scaled-FP8 .safetensors checkpoint into model.

    When offload=True, FP8 block weights remain quantized (1 byte/param) in CPU RAM
    and their per-tensor scales are returned per block for on-GPU dequantization.
    """
    raw = load_file(str(path), device="cpu")
    scales = {}
    state = {}
    for raw_key, value in raw.items():
        key = _normalize_dit_key(raw_key)
        if key in ("scaled_fp8", "comfy_quant") or key.endswith(".comfy_quant"):
            continue
        if key.endswith(".scale_weight"):
            param_key = key[: -len(".scale_weight")] + ".weight"
            scales[param_key] = value.to(dtype=torch.float32).reshape(())
            continue
        if key.endswith(".scale_input"):
            continue
        state[key] = value
    del raw

    num_blocks = len(model.blocks)
    offload_scales = [{} for _ in range(num_blocks)] if offload else None
    has_block_scales = False
    target_device = "cpu" if offload else str(device)

    processed = {}
    for key, value in state.items():
        scale = scales.get(key)
        is_block_param = key.startswith("blocks.")
        if offload and is_block_param:
            if is_fp8_tensor(value):
                processed[key] = value
                if scale is not None:
                    _, idx_str, local_name = key.split(".", 2)
                    offload_scales[int(idx_str)][local_name] = scale
                    has_block_scales = True
            else:
                processed[key] = value if value.dtype == torch.bfloat16 else value.to(dtype=torch.bfloat16)
        else:
            if is_fp8_tensor(value):
                tensor = dequantize_tensor(value, scale, target_dtype=torch.bfloat16)
            else:
                tensor = value if value.dtype == torch.bfloat16 else value.to(dtype=torch.bfloat16)
            processed[key] = tensor.to(device=target_device) if target_device != "cpu" else tensor
    del state

    model.load_state_dict(processed, assign=True, strict=True)
    del processed
    model.eval().requires_grad_(False)
    return offload_scales if has_block_scales else None


def load_expert(path, lora_path=None, device="cuda", *, offload=False):
    path = Path(path)
    config = read_expert_config(path)
    with init_empty_weights():
        model = MoBackTransformer(config)

    offload_scales = None
    if path.is_file() and path.suffix == ".safetensors":
        meta = read_safetensors_metadata(path)
        if meta.get("merged_lora", "").lower() == "true":
            lora_path = None
        offload_scales = _load_single_file_expert(path, model, device, offload=offload)
    else:
        _load_sharded_bf16(path, model, device, offload=offload)

    if offload:
        prepare_block_offload(model, lora_path, device, offload_scales=offload_scales)
    elif lora_path is not None:
        merge_lightx2v(model, lora_path, strength=1.0, merge_dtype="float32")
    return model


def load_t2v_expert(directory, device, *, lora_path=None, offload=False):
    """Load a native Wan2.2-T2V-A14B expert with optional 4-step LoRA and async block offloading."""
    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text())
    with init_empty_weights():
        model = WanT2VTransformer(config)
    _load_sharded_bf16(directory, model, device, offload=offload)
    if offload:
        prepare_block_offload(model, lora_path, device)
    elif lora_path is not None:
        merge_lightx2v(model, lora_path, strength=1.0, merge_dtype="float32")
    return model


def load_vae(args, device):
    vae_path = args.vae if hasattr(args, "vae") else args
    vae = AutoencoderKLWan.from_pretrained(str(vae_path)).to(device, torch.bfloat16).eval()
    vae.model.offload_cache = getattr(args, "offload_vae_cache", False)
    if torch.device(device).type == "cuda":
        vae.model.enable_channels_last_3d()
    return vae
