"""A standalone export node; does not load or call MiniMax H3."""

import json
from pathlib import Path

import folder_paths
import numpy as np
from PIL import Image
import torch
from comfy import model_management
from comfy_api.latest import io, ui

from .sprite_atlas import export_sprite_atlas, parse_plan_json


def _image_frames(images, mask, mask_meaning):
    if (not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[-1] not in (3, 4)
            or not torch.is_floating_point(images) or min(images.shape[:3]) <= 0):
        raise ValueError("Expected a nonempty floating IMAGE batch [frames,height,width,RGB or RGBA]")
    count, height, width, channels = images.shape
    if channels == 3 and mask is None:
        raise ValueError("RGB has no alpha. Connect one matching MASK per frame, or supply an RGBA batch")
    if channels == 4 and mask is not None:
        raise ValueError("RGBA already supplies alpha; disconnect MASK to avoid two competing alpha sources")
    if mask is not None:
        if (not isinstance(mask, torch.Tensor) or mask.shape != (count, height, width)
                or not torch.is_floating_point(mask)):
            raise ValueError(f"MASK must have exactly {count} frames of size {width}×{height}; no implicit mask repeat")
        if mask_meaning not in {"comfyui_transparency", "opacity"}:
            raise ValueError("Specify whether MASK means transparency or opacity")

    def normalized(value, field, index):
        array = value.detach().to(device="cpu", dtype=torch.float32).numpy()
        if not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
            raise ValueError(f"Frame {index} has invalid {field}; require finite values within 0..1")
        return array

    def frame_at(index):
        rgba = normalized(images[index], "IMAGE", index)
        if mask is not None:
            alpha = normalized(mask[index], "MASK", index)
            if mask_meaning == "comfyui_transparency":
                alpha = 1.0 - alpha
            rgba = np.concatenate((rgba, alpha[..., None]), axis=-1)
        return Image.fromarray(np.rint(rgba * 255).astype(np.uint8))

    return count, frame_at


class MiniMaxH3SpriteAtlasExportT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3SpriteAtlasExportT8",
            display_name="T8 Sprite Atlas Export / 透明精灵图集与循环预览",
            category="T8/MiniMax H3/Tools",
            description=("Pack existing RGBA frames, or RGB plus per-frame MASK. Exports PNG, JSON and "
                         "an offline HTML loop. Counts frames against the plan; never creates new angles "
                         "or repairs alpha. Default MASK is ComfyUI Load Image transparency (1 - alpha)."),
            inputs=[
                io.Image.Input("images"),
                io.Int.Input("expected_frames", default=1, min=1,
                             tooltip="Expected total frame count from the original animation"),
                io.String.Input("action", default="idle"),
                io.String.Input("direction", default="front"),
                io.String.Input("fps", default="24", tooltip="Number or fraction, e.g. 24000/1001"),
                io.String.Input("filename_prefix", default="sprites"),
                io.Mask.Input("mask", optional=True),
                io.Combo.Input("mask_meaning", options=["comfyui_transparency", "opacity"],
                               default="comfyui_transparency", optional=True, advanced=True),
                io.Combo.Input("texture_size", options=["1024", "2048", "4096", "8192"],
                               default="2048", optional=True, advanced=True),
                io.String.Input("clip_plan_json", default="", multiline=True, optional=True, advanced=True,
                                tooltip="Optional advanced plan with clips, pivots and expected_directions"),
            ],
            outputs=[
                io.String.Output("atlas_folder"),
                io.String.Output("manifest_path"),
                io.String.Output("preview_path"),
                io.String.Output("report_json"),
            ],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, images, expected_frames, action, direction, fps, filename_prefix,
                mask=None, mask_meaning="comfyui_transparency", texture_size="2048", clip_plan_json=""):
        count, frame_at = _image_frames(images, mask, mask_meaning)
        plan = parse_plan_json(clip_plan_json) if clip_plan_json.strip() else dict(clips=[
            dict(name=action, direction=direction, count=expected_frames, fps=fps),
        ])
        output = Path(folder_paths.get_output_directory()).resolve()
        folder = (output / "t8_sprite_atlas").resolve()
        if output not in folder.parents:
            raise ValueError("Sprite atlas directory escaped the ComfyUI output path")
        exported, report = export_sprite_atlas(
            frame_at, count, expected_frames, plan, folder,
            prefix=filename_prefix, texture_size=int(texture_size),
            check_interrupt=model_management.throw_exception_if_processing_interrupted,
        )
        manifest = str(exported / "manifest.json")
        preview = str(exported / "preview.html")
        summary = json.dumps(report, ensure_ascii=False)
        message = (f"{count} 帧 · {len(report['pages'])} 页 PNG\n"
                   f"离线循环预览：{preview}\n图集清单：{manifest}")
        return io.NodeOutput(str(exported), manifest, preview, summary, ui=ui.PreviewText(message))
