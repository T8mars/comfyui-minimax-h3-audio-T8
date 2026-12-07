"""Opt-in MiniMax H3 video conditioning bridge. Original CLIP routes are unchanged."""
import json
from pathlib import Path

import folder_paths
from comfy_api.latest import io

from .x03_projection import read_projection
from .x03_video_clip import H3ProjectedClip

_FOLDER="clip_projections"


def choices():
    # Add to, not replace, the user's original projection directories.
    folder_paths.add_model_folder_path(_FOLDER,str(Path(folder_paths.models_dir)/_FOLDER))
    return [p for p in folder_paths.get_filename_list(_FOLDER) if p.lower().endswith(".safetensors")]


class MiniMaxH3VideoConditionProjectionEXPT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=cls.__name__,is_experimental=True,category="T8/MiniMax H3/Conditioning/Experimental",
            display_name="H3 · 视频轻量编码投影 / Video Encoder Projection (EXP/T8)",
            description="在 CLIP 与视频条件节点之间接入匹配的 safetensors 投影。保留 H3 的对白标签和参考顺序。"
                        "ClipProj 支持视觉输入；纯文本 Plato Key 不提供图像投影。不会改底模、默认 32B 或原 CLIP 实例。",
            inputs=[io.Clip.Input("donor_clip"),io.Combo.Input("projection",options=choices())],
            outputs=[io.Clip.Output("clip"),io.String.Output("report_json")])

    @classmethod
    def execute(cls,donor_clip,projection):
        path=folder_paths.get_full_path_or_raise(_FOLDER,projection)
        spec=read_projection(path)
        clip=H3ProjectedClip(donor_clip,spec)
        r={"projection_name":projection,"layout":spec.layout,"taps":list(spec.taps),"accepts_visual_tokens":spec.accepts_visual_tokens,
           "input_width":spec.per_tap_width,"output_width":5120,"status":"prepared_not_encoded",
           "tokenizer":"native MiniMax H3 video","changes_donor_original":False}
        return io.NodeOutput(clip,json.dumps(r,ensure_ascii=False))


NODES=[MiniMaxH3VideoConditionProjectionEXPT8]
