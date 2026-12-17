"""Qwen3-VL video queries and Wan connector."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from inspect import signature
from typing import Mapping, Sequence

import torch
from torch import nn
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLModel,
    Qwen3VLPreTrainedModel,
    Qwen3VLTextModel,
    Qwen3VLVisionModel,
)

from .qwen_multimodal_input import DEFAULT_SYSTEM_PROMPT, QueryMultimodalInputProtocol


# The explicit key mappings remove "model." already. Transformers 4.57
# otherwise strips that prefix a second time and discards the mapped keys.
class _StandaloneTextModel(Qwen3VLTextModel):
    base_model_prefix = ""
    _keys_to_ignore_on_load_unexpected = [r"^model\.visual\.", r"^lm_head\.weight$"]


class _StandaloneVisionModel(Qwen3VLVisionModel):
    base_model_prefix = ""
    _keys_to_ignore_on_load_unexpected = [r"^model\.language_model\.", r"^lm_head\.weight$"]


class _QueryQwen3VLModel(Qwen3VLModel):
    """Assemble pretrained components without initializing a second decoder.

    The inherited official forward owns visual scattering and DeepStack injection.
    No post_init is needed: both supplied components already have their weights.
    """

    # Older Qwen versions infer media types directly from the input IDs.
    _rope_uses_types = "mm_token_type_ids" in signature(Qwen3VLModel.get_rope_index).parameters

    def __init__(self, config, language_model, visual=None):
        Qwen3VLPreTrainedModel.__init__(self, config)
        self.language_model = language_model
        self.visual = visual
        self.rope_deltas = None

    def prefix_positions(self, tokens):
        input_ids = tokens["input_ids"]
        kwargs = {}
        if self._rope_uses_types:
            types = tokens.get("mm_token_type_ids")
            if types is None:
                types = (input_ids == self.config.image_token_id).long()
                types.masked_fill_(input_ids == self.config.video_token_id, 2)
            kwargs["mm_token_type_ids"] = types
        positions, _ = self.get_rope_index(
            input_ids,
            image_grid_thw=tokens.get("image_grid_thw"),
            video_grid_thw=tokens.get("video_grid_thw"),
            attention_mask=tokens["attention_mask"],
            **kwargs,
        )
        return positions


class QueryConnectorRMSNorm(nn.Module):
    """Qwen-Image 2.1 zero-centered scale: FP32 RMS and effective weight 1+w."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))
        self.eps = 1e-6

    def forward(self, hidden_states):
        value = hidden_states.float()
        value = value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + self.eps)
        return (value * (1.0 + self.weight.float())).to(hidden_states.dtype)


@dataclass(frozen=True)
class Qwen3VLQueryConditionerConfig:
    base_model_path: str = "Qwen/Qwen3-VL-8B-Instruct"
    num_image_queries: int = 256
    num_video_queries: int = 512
    wan_text_dim: int = 4096
    max_text_tokens: int = 1024
    lora_rank: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.0
    system_prompt: str = "You are a helpful assistant."
    multimodal_system_prompt: str = DEFAULT_SYSTEM_PROMPT
    video_frame_count: int = 13
    max_condition_tokens: int = 16384
    load_visual_backbone: bool = False
    attention_implementation: str = "sdpa"
    # These values are part of the checkpoint's architecture/input contract.
    backbone_scope: str = "qwen3_vl_language_lora_frozen_optional_vision"
    query_readout: str = "pre_final_rmsnorm_task_rmsnorm_v1"
    input_policy: str = "caption_or_native_media_task_queries_v2"

    def __post_init__(self):
        for name in (
            "num_image_queries",
            "num_video_queries",
            "wan_text_dim",
            "max_text_tokens",
            "lora_rank",
            "lora_alpha",
            "video_frame_count",
            "max_condition_tokens",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.lora_dropout != 0:
            raise ValueError("MoBack-Turbo query conditioning requires LoRA dropout=0")
        if (
            self.backbone_scope != "qwen3_vl_language_lora_frozen_optional_vision"
            or self.query_readout != "pre_final_rmsnorm_task_rmsnorm_v1"
        ):
            raise ValueError("Unsupported Qwen backbone/readout contract")
        if self.input_policy != "caption_or_native_media_task_queries_v2":
            raise ValueError("Unsupported query input policy")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Mapping) -> "Qwen3VLQueryConditionerConfig":
        config = dict(values)
        # Early Turbo weights serialized the input policy under its original name.
        if config.get("input_policy") == "caption_or_krea_native_media_task_queries_v2":
            config["input_policy"] = "caption_or_native_media_task_queries_v2"
        return cls(**config)


class Qwen3VLQueryConditioner(nn.Module):
    def __init__(
        self,
        config: Qwen3VLQueryConditionerConfig,
        *,
        torch_dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        from peft import LoraConfig, get_peft_model
        from transformers import AutoConfig, AutoProcessor

        self.config = config
        qwen_config = AutoConfig.from_pretrained(config.base_model_path)
        backbone = self._load_text_backbone(config, torch_dtype)
        visual = (
            self._load_visual_backbone(config, qwen_config, torch_dtype)
            if config.load_visual_backbone
            else None
        )
        backbone.requires_grad_(False)
        backbone.config.use_cache = False
        # Load the complete pretrained decoder first, then bypass its final norm.
        # This owned backbone always returns the raw last-block output, regardless
        # of Transformers hidden-state capture conventions, including recompute.
        backbone.norm = nn.Identity()
        # Wrapping only the text model makes suffix targeting unambiguous: the
        # vision tower cannot accidentally receive adapters with matching names.
        adapter = LoraConfig(
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            bias="none",
        )
        # T8: PEFT 0.20 probes torchao even for unquantized Linear layers.
        # Select PEFT's own dense implementation for this adapter only.
        from importlib import metadata
        from packaging.version import Version
        try:
            legacy_ao = Version(metadata.version("torchao")) < Version("0.16")
        except metadata.PackageNotFoundError:
            legacy_ao = False
        if (legacy_ao and Version(metadata.version("peft")) >= Version("0.20")
                and hasattr(adapter, "_register_custom_module")):
            from peft.tuners.lora.layer import Linear
            adapter._register_custom_module({nn.Linear: Linear})
        language_model = get_peft_model(
            backbone, adapter,
            autocast_adapter_dtype=False,
        )
        if visual is not None:
            visual.eval().requires_grad_(False)
        self.backbone = _QueryQwen3VLModel(qwen_config, language_model, visual)
        self.processor = AutoProcessor.from_pretrained(config.base_model_path)
        self.tokenizer = self.processor.tokenizer
        self.tokenizer.padding_side = "right"
        self.tokenizer.truncation_side = "right"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        hidden_size = backbone.config.hidden_size
        self.image_queries = nn.Parameter(
            torch.empty(config.num_image_queries, hidden_size, dtype=torch.float32)
        )
        self.video_queries = nn.Parameter(
            torch.empty(config.num_video_queries, hidden_size, dtype=torch.float32)
        )
        nn.init.normal_(self.image_queries, std=backbone.config.initializer_range)
        nn.init.normal_(self.video_queries, std=backbone.config.initializer_range)
        self.connector_norm = QueryConnectorRMSNorm(hidden_size)
        self.connector_mlp = nn.Sequential(
            nn.Linear(hidden_size, config.wan_text_dim, dtype=torch.float32),
            nn.GELU(),
            nn.Linear(config.wan_text_dim, config.wan_text_dim, dtype=torch.float32),
        )
        # Preserve the stored adapter precision alongside the BF16 backbone.
        for parameter in self.backbone.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.float()
        self.to(device=device)

    @staticmethod
    def _load_visual_backbone(config, qwen_config, torch_dtype):
        model, info = _StandaloneVisionModel.from_pretrained(
            config.base_model_path,
            config=qwen_config.vision_config,
            dtype=torch_dtype,
            attn_implementation=config.attention_implementation,
            key_mapping={r"^model\.visual\.": ""},
            output_loading_info=True,
        )
        if (
            info.get("missing_keys")
            or info.get("mismatched_keys")
            or info.get("error_msgs")
            or info.get("unexpected_keys")
        ):
            raise RuntimeError(f"Qwen visual checkpoint did not load completely: {info}")
        return model

    @staticmethod
    def _load_text_backbone(config, torch_dtype):
        from transformers import AutoConfig

        source_config = AutoConfig.from_pretrained(config.base_model_path)
        if source_config.model_type != "qwen3_vl":
            raise ValueError("base_model_path must point to a full Qwen3-VL pretrained checkpoint")
        # Explicit mapping avoids silently initializing the decoder when extracting
        # it from a full multimodal checkpoint. Safetensors only loads matched keys.
        model, info = _StandaloneTextModel.from_pretrained(
            config.base_model_path,
            config=source_config.text_config,
            dtype=torch_dtype,
            attn_implementation=config.attention_implementation,
            key_mapping={r"^model\.language_model\.": ""},
            output_loading_info=True,
        )
        if (
            info.get("missing_keys")
            or info.get("mismatched_keys")
            or info.get("error_msgs")
            or info.get("unexpected_keys")
        ):
            raise RuntimeError(f"Qwen text checkpoint did not load completely: {info}")
        return model

    @property
    def device(self) -> torch.device:
        return self.image_queries.device

    def train(self, mode=True):
        super().train(mode)
        if self.backbone.visual is not None:
            self.backbone.visual.eval()
        return self

    def tokenize(self, prompts: Sequence[str]) -> dict[str, torch.Tensor]:
        if isinstance(prompts, str) or not prompts or any(not isinstance(p, str) for p in prompts):
            raise ValueError(
                "prompts must be a nonempty sequence of strings (empty strings are valid)"
            )
        # Queries follow the padded prefix and use positions derived from valid
        # text lengths, so right padding preserves their logical context/positions.
        # Left padding creates entirely masked causal query rows; the 810e BF16
        # SDPA path can produce NaNs there that spread through later layers.
        self.tokenizer.padding_side = "right"
        rendered = [
            self.tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": self.config.system_prompt},
                    {"role": "user", "content": prompt},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for prompt in prompts
        ]
        tokens = self.tokenizer(
            rendered,
            padding=True,
            truncation=True,
            max_length=self.config.max_text_tokens,
            add_special_tokens=False,
            return_tensors="pt",
        )
        return {key: tokens[key].to(self.device) for key in ("input_ids", "attention_mask")}

    def prepare_multimodal_inputs(
        self,
        prompts,
        source_videos,
        video_fps,
        reference_images=None,
        anchor_pixel_indices=None,
        reference_kind_ids=None,
        drop_reference_images=False,
    ):
        if self.processor is None or self.backbone.visual is None:
            raise ValueError("Source/reference inputs require load_visual_backbone=True")
        # Right padding keeps the chat prefix stable before the learned queries.
        self.processor.tokenizer.padding_side = "right"
        protocol = QueryMultimodalInputProtocol(self.processor, self.config)
        processed, _ = protocol._prepare_inputs(
            prompts,
            source_videos,
            video_fps,
            reference_images,
            anchor_pixel_indices,
            reference_kind_ids,
            drop_reference_images,
        )
        return {
            name: value.to(self.device)
            for name, value in processed.items()
            if torch.is_tensor(value)
        }

    def forward(
        self,
        prompts: Sequence[str],
        *,
        task: str,
        source_videos: torch.Tensor | None = None,
        video_fps: Sequence[float] | torch.Tensor | None = None,
        reference_images: torch.Tensor | None = None,
        anchor_pixel_indices: torch.Tensor | None = None,
        reference_kind_ids: torch.Tensor | None = None,
        drop_reference_images: bool = False,
    ) -> torch.Tensor:
        if task not in {"image", "video"}:
            raise ValueError("task must be 'image' or 'video'")
        learned_queries = self.image_queries if task == "image" else self.video_queries
        query_count = learned_queries.shape[0]
        if source_videos is None:
            if (
                any(
                    value is not None
                    for value in (
                        video_fps,
                        reference_images,
                        anchor_pixel_indices,
                        reference_kind_ids,
                    )
                )
                or drop_reference_images
            ):
                raise ValueError("Reference/timeline arguments require source_videos")
            tokens = self.tokenize(prompts)
            prefix_positions = (tokens["attention_mask"].long().cumsum(-1) - 1).clamp_min(0)
            prefix_positions = prefix_positions.unsqueeze(0).expand(3, -1, -1)
        else:
            if video_fps is None:
                raise ValueError(
                    "Source media requires sampled video_fps, including single-frame sources"
                )
            tokens = self.prepare_multimodal_inputs(
                prompts,
                source_videos,
                video_fps,
                reference_images,
                anchor_pixel_indices,
                reference_kind_ids,
                drop_reference_images,
            )
            # Compute M-RoPE while the original token IDs are available. Passing
            # only expanded inputs_embeds otherwise loses image/video positions.
            prefix_positions = self.backbone.prefix_positions(tokens)
        prefix = self.backbone.get_input_embeddings()(tokens["input_ids"])
        queries = learned_queries.to(prefix.dtype).unsqueeze(0).expand(prefix.shape[0], -1, -1)
        inputs_embeds = torch.cat((prefix, queries), dim=1)
        mask = torch.cat(
            (
                tokens["attention_mask"],
                tokens["attention_mask"].new_ones(prefix.shape[0], query_count),
            ),
            dim=1,
        )
        # A multimodal prefix's rotary extent can differ from its token count.
        # Continue each sample after its largest valid temporal/spatial position.
        starts = (
            prefix_positions.masked_fill(~tokens["attention_mask"].bool().unsqueeze(0), -1).amax(
                dim=(0, 2)
            )
            + 1
        )
        query_positions = starts[:, None] + torch.arange(query_count, device=self.device)[None, :]
        position_ids = torch.cat(
            (prefix_positions, query_positions.unsqueeze(0).expand(3, -1, -1)), dim=-1
        )
        media = {
            name: tokens[name]
            for name in ("pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw")
            if name in tokens
        }
        hidden = self.backbone(
            inputs_embeds=inputs_embeds,
            attention_mask=mask,
            position_ids=position_ids,
            use_cache=False,
            return_dict=True,
            **media,
        ).last_hidden_state[:, -query_count:]
        hidden = self.connector_norm(hidden.to(self.connector_mlp[0].weight.dtype))
        return self.connector_mlp(hidden)

    def load_query_weights(
        self, state_dict: Mapping[str, torch.Tensor], strict: bool = True
    ):
        parameters = {name: p for name, p in self.named_parameters() if p.requires_grad}
        missing = parameters.keys() - state_dict.keys()
        unexpected = state_dict.keys() - parameters.keys()
        if strict and (missing or unexpected):
            raise RuntimeError(
                f"Query weight keys mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}"
            )
        for name in parameters.keys() & state_dict.keys():
            if parameters[name].shape != state_dict[name].shape:
                raise RuntimeError(
                    f"Query weight shape mismatch for {name}: {state_dict[name].shape} != {parameters[name].shape}"
                )
        with torch.no_grad():
            for name in parameters.keys() & state_dict.keys():
                parameters[name].copy_(state_dict[name])
        return torch.nn.modules.module._IncompatibleKeys(sorted(missing), sorted(unexpected))
