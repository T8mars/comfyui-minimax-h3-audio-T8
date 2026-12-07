"""Explicit shot postprocess/transport, using stock Core and existing T8 filters."""

import json
from pathlib import Path

import folder_paths
from comfy_api.latest import InputImpl, io, ui

from .performance_delivery import write_verified_rgb_master
from .performance_transfer import _validate_pcm
from .shot_stability import stabilize_shots


class MiniMaxH3ShotStabilityDeliveryT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=cls.__name__, display_name="H3 Shot Stability · Deliver / 分镜稳定与原音交付 (EXP/T8)",
            category="T8/MiniMax H3/Editing/Experimental", is_experimental=True, is_output_node=True,
            description="Run the existing Core Video Deflicker and/or T8 masked color by explicit shot. "
            "Protect flash frames, join without retiming and save FFV1 RGB/unchanged PCM plus a lossy review MP4. "
            "An empty plan bypasses all filtering. No changes to the input clip or any prior workflow.",
            inputs=[
                io.Image.Input("images"),
                io.String.Input("plan_json", multiline=True, default='{"shots":[],"protect":[]}'),
                io.String.Input("filename_prefix", default="shot_stability"),
                io.Float.Input("fps", default=24.0, min=1.0, max=120.0),
                io.Float.Input("core_strength", default=1.0, min=0.0, max=100.0),
                io.Float.Input("core_threshold", default=.1, min=0.0, max=1.0, step=.01),
                io.Combo.Input("core_direction", options=["bidirectional", "forward"], default="bidirectional"),
                io.Float.Input("color_strength", default=1.0, min=0.0, max=1.0),
                io.Boolean.Input("flow_uses_guide", default=False),
                io.Custom("OPTICAL_FLOW").Input("optical_flow", optional=True),
                io.Image.Input("guide_frames", optional=True),
                io.Mask.Input("color_mask", optional=True),
                io.Audio.Input("original_audio", optional=True),
            ],
            outputs=[io.Image.Output("frames"), io.Video.Output("preview"),
                     io.String.Output("master_path"), io.String.Output("report_json")],
        )

    @classmethod
    def execute(cls, images, plan_json, filename_prefix, original_audio=None, **options):
        frames, info = stabilize_shots(images, plan_json, **options)
        _validate_pcm(original_audio, len(frames))
        info["original_pcm_connected"] = original_audio is not None
        output = Path(folder_paths.get_output_directory()).resolve()
        root = (output / "T8_ShotStability").resolve()
        if output not in root.parents:
            raise ValueError("Shot stability output escaped ComfyUI output root")
        dest, report = write_verified_rgb_master(
            frames, original_audio, info, root, filename_prefix,
            schema="t8.h3.shot-stability-delivery/v1", operation="Shot stability delivery",
        )
        view = dest / "review.mp4"
        rel = view.relative_to(output)
        item = ui.SavedResult(rel.name, rel.parent.as_posix(), io.FolderType.output)
        return io.NodeOutput(frames, InputImpl.VideoFromFile(str(view)), str(dest / "master.mkv"),
                             json.dumps(report, ensure_ascii=False), ui=ui.PreviewVideo([item]))


NODES = [MiniMaxH3ShotStabilityDeliveryT8]
