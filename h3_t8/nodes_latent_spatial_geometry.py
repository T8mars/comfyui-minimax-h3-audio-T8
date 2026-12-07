"""Opt-in H3 plan and spatial companion inputs for second-pass workflows."""

from __future__ import annotations

import json
from comfy_api.latest import io
import torch

from .latent_spatial_geometry import (
    CELL,
    MODES,
    applied,
    attach_plan,
    conditioning_for_plan,
    transform,
    transform_mask,
)

CATEGORY = "T8/MiniMax H3/Latent/Two Pass"


class MiniMaxH3SpatialPlanT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3SpatialPlanT8",
            display_name="H3 Spatial Plan / H3 放大裁剪补边规划 (T8)",
            category=CATEGORY,
            description="Plan a source-aligned resize, cover crop or contain pad before a T8 2D/3D learned latent upscaler. The same plan is later consumed by conditioning and control nodes.",
            inputs=[
                io.Latent.Input("latent"),
                io.Int.Input("width", default=896, min=32, max=None, step=32),
                io.Int.Input("height", default=512, min=32, max=None, step=32),
                io.Combo.Input("mode", options=list(MODES), default="resize"),
                io.Float.Input("anchor_x", default=0.5, min=0, max=1, step=0.01),
                io.Float.Input("anchor_y", default=0.5, min=0, max=1, step=0.01),
            ],
            outputs=[
                io.Latent.Output("planned_latent"),
                io.String.Output("report_json"),
            ],
        )

    @classmethod
    def execute(cls, latent, width, height, mode, anchor_x=0.5, anchor_y=0.5):
        planned, report = attach_plan(latent, width, height, mode, anchor_x, anchor_y)
        return io.NodeOutput(planned, json.dumps(report, sort_keys=True))


class MiniMaxH3SpatialPass2ConditioningT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3SpatialPass2ConditioningT8",
            display_name="H3 Spatial Pass 2 / H3 二采条件同源 (T8)",
            category=CATEGORY,
            description="Apply the resolved upscale geometry to source-grid endpoints and optional canvas-aligned references. Independent reference images are unchanged by default.",
            inputs=[
                io.Latent.Input("upscaled_latent"),
                io.Conditioning.Input("source_conditioning"),
                io.Boolean.Input("canvas_refs", default=False),
            ],
            outputs=[
                io.Conditioning.Output("conditioning"),
                io.String.Output("report_json"),
            ],
        )

    @classmethod
    def execute(cls, upscaled_latent, source_conditioning, canvas_refs=False):
        plan = applied(upscaled_latent)
        result, count = conditioning_for_plan(
            source_conditioning, plan, canvas_refs=canvas_refs
        )
        return io.NodeOutput(
            result, json.dumps({"geometry": plan, **count}, sort_keys=True)
        )


class MiniMaxH3SpatialControlT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3SpatialControlT8",
            display_name="H3 Spatial Control / H3 二采控制图与遮罩同源 (T8)",
            category=CATEGORY,
            description="Apply the resolved transform to source-canvas images and region masks. Feed the results to the existing control setup; model patches are not changed by this node. Pads do not contribute control.",
            inputs=[
                io.Latent.Input("upscaled_latent"),
                io.Image.Input("images", optional=True),
                io.Mask.Input("mask", optional=True),
            ],
            outputs=[
                io.Image.Output("images"),
                io.Mask.Output("mask"),
                io.String.Output("report_json"),
            ],
        )

    @classmethod
    def execute(cls, upscaled_latent, images=None, mask=None):
        plan = applied(upscaled_latent)
        if images is None and mask is None:
            raise ValueError("请连接第 1 采原画布上的控制图或控制遮罩")
        if images is not None:
            if not isinstance(images, torch.Tensor) or images.ndim != 4:
                raise ValueError("控制图需要实际 IMAGE [B,H,W,C]")
            images = transform(images.movedim(-1, 1), plan, unit=CELL).movedim(1, -1)
        status = "absent"
        if mask is not None:
            mask, status = transform_mask(mask, plan, pad_fill=0.0)
        return io.NodeOutput(
            images, mask, json.dumps({"geometry": plan, "mask": status}, sort_keys=True)
        )


NODES = [
    MiniMaxH3SpatialPlanT8,
    MiniMaxH3SpatialPass2ConditioningT8,
    MiniMaxH3SpatialControlT8,
]
