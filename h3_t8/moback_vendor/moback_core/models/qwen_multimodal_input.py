"""Media and prompt preparation for Qwen3-VL."""

from __future__ import annotations

import math
import re
from types import SimpleNamespace
from typing import Sequence

import torch


DEFAULT_SYSTEM_PROMPT = (
    "Understand the source video and the editing instruction. Describe the "
    "intended edited video through visual features."
)


class QwenMultimodalInputProtocol:
    """Prepare native media, numbered references and the exact chat prefix."""

    @staticmethod
    def _normalized_video_to_uint8(video: torch.Tensor) -> torch.Tensor:
        if video.ndim != 4 or video.shape[1] != 3:
            raise ValueError(
                f"Each source video must have shape [F, 3, H, W], got {tuple(video.shape)}"
            )
        if video.shape[0] < 1:
            raise ValueError("Source video must contain at least one frame")
        video = video.detach().to(device="cpu", dtype=torch.float32)
        return video.add(1.0).mul_(0.5).clamp_(0.0, 1.0).mul_(255.0).round_().to(torch.uint8)

    @staticmethod
    def _uniform_frame_indices(
        total_frame_count: int,
        requested_frame_count: int,
    ) -> list[int]:
        if total_frame_count < 1:
            raise ValueError("Source video must contain at least one frame")
        if requested_frame_count < 1:
            raise ValueError("requested_frame_count must be positive")
        selected_frame_count = min(total_frame_count, requested_frame_count)
        if selected_frame_count == 1:
            return [0]
        return (
            torch.linspace(
                0,
                total_frame_count - 1,
                selected_frame_count,
                dtype=torch.float64,
            )
            .round()
            .to(torch.long)
            .tolist()
        )

    @staticmethod
    def _prepare_native_videos(
        source_videos: torch.Tensor,
        video_fps: Sequence[float] | torch.Tensor,
        video_frame_count: int,
    ) -> tuple[list[torch.Tensor], list[dict]]:
        if source_videos.ndim != 5 or source_videos.shape[2] != 3:
            raise ValueError(
                f"source_videos must have shape [B, F, 3, H, W], got {tuple(source_videos.shape)}"
            )
        batch_size, total_frame_count, _, height, width = source_videos.shape
        if torch.is_tensor(video_fps):
            fps_values = video_fps.detach().to(device="cpu").flatten().tolist()
        else:
            fps_values = list(video_fps)
        if len(fps_values) != batch_size:
            raise ValueError(
                "video_fps count must match visual batch size: "
                f"fps={len(fps_values)}, batch={batch_size}"
            )

        videos: list[torch.Tensor] = []
        metadata: list[dict] = []
        frame_indices = QwenMultimodalInputProtocol._uniform_frame_indices(
            total_frame_count,
            video_frame_count,
        )
        for sample_index, raw_fps in enumerate(fps_values):
            fps = float(raw_fps)
            if not math.isfinite(fps) or fps <= 0.0:
                raise ValueError(
                    "Every sampled video FPS must be finite and positive, got "
                    f"{fps} at batch index {sample_index}"
                )
            videos.append(
                QwenMultimodalInputProtocol._normalized_video_to_uint8(
                    source_videos[sample_index, frame_indices]
                )
            )
            metadata.append(
                {
                    "total_num_frames": total_frame_count,
                    "fps": fps,
                    "frames_indices": frame_indices.copy(),
                    "height": height,
                    "width": width,
                    "duration": total_frame_count / fps,
                }
            )
        return videos, metadata

    def _build_sample_content(
        self,
        instruction: str,
        reference_bindings: list[dict] | None = None,
        source_is_image: bool = False,
        drop_reference_images: bool = False,
    ) -> list[dict]:
        # Stage 1 keeps its source-only protocol. In Stage 2 even an empty list
        # gives Task A the same named <Video 1> block as Tasks B/C.
        if reference_bindings is not None:
            for modality, raw_index in re.findall(
                r"<(Video|Picture)\s+(\d+)>", instruction, re.IGNORECASE
            ):
                index = int(raw_index)
                count = 1 if modality.lower() == "video" else len(reference_bindings)
                if not 1 <= index <= count:
                    raise ValueError(
                        f"Prompt references <{modality} {index}> but only {count} {modality.lower()} input(s) exist"
                    )
            if source_is_image:
                # Keep reference Picture indices unchanged; name the source
                # separately so source/background cannot swap roles.
                instruction = re.sub(
                    r"<Video\s+1>", "<Source Image>", instruction, flags=re.IGNORECASE
                )
                content = [
                    {"type": "text", "text": "<Source Image>: source image.\n"},
                    {"type": "image"},
                ]
            else:
                content = [
                    {"type": "text", "text": "<Video 1>: source video.\n"},
                    {"type": "video"},
                ]
            # Guidance validates against the original bindings, then drops only
            # their media/description blocks. Keep the instruction verbatim.
            for index, binding in enumerate([] if drop_reference_images else reference_bindings, 1):
                role = {
                    0: "background appearance reference",
                    1: "full edited frame",
                    2: "foreground selection mask (white: retain; black: replace)",
                }[binding["kind"]]
                content.extend(
                    [
                        {
                            "type": "text",
                            "text": (
                                f"\n<Picture {index}>: {role}; target clip frame {binding['frame']} "
                                f"({binding['seconds']:.3f}s).\n"
                            ),
                        },
                        {"type": "image"},
                    ]
                )
            content.append({"type": "text", "text": "\nEditing instruction:\n" + str(instruction)})
            return content
        content: list[dict] = [
            {
                "type": "text",
                "text": "Source image:" if source_is_image else "Source video:",
            },
            {"type": "image" if source_is_image else "video"},
        ]
        content.append(
            {
                "type": "text",
                "text": f"Editing instruction:\n{str(instruction)}",
            }
        )
        return content

    @staticmethod
    def _prepare_reference_images(
        reference_images, anchor_pixel_indices, reference_kind_ids, source_videos, video_metadata
    ):
        if reference_images.ndim != 5 or reference_images.shape[2] != 3:
            raise ValueError("reference_images must have shape [B, R, 3, H, W]")
        batch_size, count = reference_images.shape[:2]
        if batch_size != source_videos.shape[0]:
            raise ValueError("Reference batch size must match the source videos")
        expected = (batch_size, count)
        if anchor_pixel_indices is None or tuple(anchor_pixel_indices.shape) != expected:
            raise ValueError(f"anchor_pixel_indices must have shape {expected}")
        if reference_kind_ids is None or tuple(reference_kind_ids.shape) != expected:
            raise ValueError(f"reference_kind_ids must have shape {expected}")
        anchors = anchor_pixel_indices.detach().cpu()
        kinds = reference_kind_ids.detach().cpu()
        if torch.any(anchors < 0) or torch.any(anchors >= source_videos.shape[1]):
            raise ValueError("Reference anchors must lie within the source clip timeline")
        if torch.any((kinds != 0) & (kinds != 1) & (kinds != 2)):
            raise ValueError(
                "Reference kind must be 0 (background), 1 (edited frame), or 2 (foreground mask)"
            )
        images, bindings = [], []
        for sample_index in range(batch_size):
            if count:
                images.extend(
                    QwenMultimodalInputProtocol._normalized_video_to_uint8(
                        reference_images[sample_index]
                    ).unbind(0)
                )
            bindings.append(
                [
                    {
                        "frame": int(frame),
                        "seconds": int(frame) / video_metadata[sample_index]["fps"],
                        "kind": int(kind),
                    }
                    for frame, kind in zip(
                        anchors[sample_index].tolist(), kinds[sample_index].tolist()
                    )
                ]
            )
        return images, bindings

    def _validate_condition_token_count(self, observed: int):
        if observed > self.config.max_condition_tokens:
            raise ValueError(
                "The native timeline-preserving Qwen condition exceeds the "
                "explicit safety limit. Reduce the input resolution/clip "
                "length or intentionally raise max_condition_tokens. "
                f"observed={observed}, "
                f"configured={self.config.max_condition_tokens}"
            )

    def _prepare_inputs(
        self,
        instructions: Sequence[str],
        source_videos: torch.Tensor,
        video_fps: Sequence[float] | torch.Tensor,
        reference_images: torch.Tensor | None = None,
        anchor_pixel_indices: torch.Tensor | None = None,
        reference_kind_ids: torch.Tensor | None = None,
        drop_reference_images: bool = False,
    ):
        if source_videos.ndim != 5:
            raise ValueError(
                f"source_videos must have shape [B, F, 3, H, W], got {tuple(source_videos.shape)}"
            )
        batch_size = source_videos.shape[0]
        if len(instructions) != batch_size:
            raise ValueError("Instruction count must match visual batch size")

        videos, video_metadata = self._prepare_native_videos(
            source_videos,
            video_fps,
            self.config.video_frame_count,
        )
        images = []
        reference_bindings = None
        if reference_images is not None:
            images, reference_bindings = self._prepare_reference_images(
                reference_images,
                anchor_pixel_indices,
                reference_kind_ids,
                source_videos,
                video_metadata,
            )
        if drop_reference_images:
            images = []
        source_is_image = source_videos.shape[1] == 1
        if source_is_image:
            # The source and references follow their chat-template order for
            # every batch item, including the unconditional CFG half.
            reference_count = (
                0
                if reference_images is None or drop_reference_images
                else reference_images.shape[1]
            )
            reference_list = images
            images = []
            for sample_index, video in enumerate(videos):
                images.append(video[0])
                images.extend(
                    reference_list[
                        sample_index * reference_count : (sample_index + 1) * reference_count
                    ]
                )
        conversations = []
        for sample_index in range(batch_size):
            content = self._build_sample_content(
                instructions[sample_index],
                None if reference_bindings is None else reference_bindings[sample_index],
                source_is_image=source_is_image,
                **({"drop_reference_images": True} if drop_reference_images else {}),
            )
            conversations.append(
                [
                    {
                        "role": "system",
                        "content": [
                            {
                                "type": "text",
                                "text": self.config.system_prompt,
                            }
                        ],
                    },
                    {"role": "user", "content": content},
                ]
            )

        prompts = [
            self.processor.apply_chat_template(
                conversation,
                tokenize=False,
                add_generation_prompt=True,
            )
            for conversation in conversations
        ]
        if not source_is_image:
            # Qwen adds vision boundaries around each timestamped frame group.
            # Leave just the video placeholder so processors that expand it in
            # place don't retain a second pair around the entire clip.
            video = self.processor.video_token
            wrapped = self.processor.vision_start_token + video + self.processor.vision_end_token
            prompts = [prompt.replace(wrapped, video, 1) for prompt in prompts]
        processed = self.processor(
            text=prompts,
            **({"images": images} if images else {}),
            **(
                {}
                if source_is_image
                else dict(videos=videos, video_metadata=video_metadata, do_sample_frames=False)
            ),
            padding=True,
            return_tensors="pt",
        )
        prefix_lengths = []
        if source_is_image:
            content_start = "Source image:" if reference_bindings is None else "<Source Image>:"
        else:
            content_start = "Source video:" if reference_bindings is None else "<Video 1>:"
        tokenizer = self.processor.tokenizer
        for sample_index, prompt in enumerate(prompts):
            content_offset = prompt.find(content_start)
            if content_offset < 0:
                raise RuntimeError(
                    "The controlled Qwen prompt is missing its source-video content boundary"
                )
            prefix_ids = tokenizer(
                prompt[:content_offset],
                add_special_tokens=False,
                return_attention_mask=False,
            )["input_ids"]
            observed_prefix = processed["input_ids"][sample_index, : len(prefix_ids)].tolist()
            if observed_prefix != list(prefix_ids):
                raise RuntimeError(
                    "Qwen chat-template prefix tokenization is not stable at the content boundary"
                )
            prefix_lengths.append(len(prefix_ids))
        prefix_lengths = torch.tensor(prefix_lengths, dtype=torch.long)
        condition_lengths = (
            processed["attention_mask"].sum(dim=1).to(dtype=torch.long) - prefix_lengths
        )
        self._validate_condition_token_count(int(condition_lengths.max().item()))
        return processed, prefix_lengths


class QueryMultimodalInputProtocol(QwenMultimodalInputProtocol):
    """Adapt the Query configuration to the shared multimodal input protocol."""

    def __init__(self, processor, config):
        self.processor = processor
        self.config = SimpleNamespace(
            video_frame_count=config.video_frame_count,
            max_condition_tokens=config.max_condition_tokens,
            system_prompt=config.multimodal_system_prompt,
        )
