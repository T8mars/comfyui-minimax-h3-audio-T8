"""Dedicated pi-H3 adapter and optional direct DWD sampling."""
import json
import logging

import folder_paths
from comfy_api.latest import io
import comfy.utils
from comfy_extras.nodes_custom_sampler import SamplerCustomAdvanced
from comfy_extras.nodes_minimax_h3 import MiniMaxH3SigmaShift

from .pih3_contract import PROFILES, overlays, schedule
from .pih3_dwd import attach, sample_with_pixels

CATEGORY = "T8/MiniMax H3/Sampling/Experimental"
LOG = logging.getLogger(__name__)


class MiniMaxH3PiH3SetupEXPT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=cls.__name__,display_name="H3 pi-H3 · 专用适配器与步表 / Adapter & Schedule (EXP/T8)",
            category=CATEGORY,is_experimental=True,
            description="普通或 DWD pi-H3 适配器，不是通用 LoRA。先给底模接原来的补丁，再选实际权重代际与步数。"
                        "普通版用标准自定义采样与 VAE；DWD 版用 T8 pi-H3 DWD 采样。两个模式都保留真正的 AV latent。",
            inputs=[
                io.Model.Input("model"),io.Combo.Input("adapter",options=folder_paths.get_filename_list("loras")),
                io.Combo.Input("recipe",options=[*PROFILES,"custom"],default="1.5 / 4 steps"),
                io.Float.Input("lora_strength",default=1.,min=-100.,max=100.,step=.01),
                io.Float.Input("video_shift",default=12.,min=.01,max=100.,step=.01),
                io.Float.Input("audio_shift",default=3.,min=.01,max=100.,step=.01),
                io.Int.Input("custom_steps",default=4,min=1,max=4096,optional=True),
                io.Float.Input("custom_min_raw",default=0.,min=0.,max=1.,step=.001,optional=True),
                io.Float.Input("custom_max_raw",default=1.,min=0.,max=1.,step=.001,optional=True),
                io.Float.Input("custom_tail",default=.5,min=.001,max=10.,step=.001,optional=True),
            ],outputs=[io.Model.Output("model"),io.Sigmas.Output("sigmas"),io.String.Output("report_json")])

    @classmethod
    def execute(cls, model, adapter, recipe, lora_strength, video_shift, audio_shift,
                custom_steps=4,custom_min_raw=0.,custom_max_raw=1.,custom_tail=.5):
        path=folder_paths.get_full_path_or_raise("loras",adapter)
        data=comfy.utils.load_torch_file(path,safe_load=True)
        chosen,head,coverage=overlays(model,data,lora_strength)
        if head:
            chosen=attach(chosen,head)
        shifted=MiniMaxH3SigmaShift.execute(chosen,video_shift,audio_shift).result[0]
        min_raw=custom_min_raw
        if recipe=="custom":
            steps,max_raw,tail=custom_steps,custom_max_raw,custom_tail
        else:
            steps,max_raw,tail=PROFILES[recipe]
            min_raw=0.
        sigmas=schedule(shifted.get_model_object("model_sampling"),steps,min_raw,max_raw,tail)
        if coverage["unmatched_tensors"]:
            LOG.warning("pi-H3 adapter %s: no matching module for %s",adapter,coverage["unmatched_tensors"])
        report={"stage":"prepared_not_sampled","adapter":adapter,"profile":recipe,"steps":steps,"dwd_pixel_head":bool(head),
                "sigmas":sigmas.tolist(),"shift_video":video_shift,"shift_audio":audio_shift,
                "lora_strength":lora_strength,"coverage":coverage}
        return io.NodeOutput(shifted,sigmas,json.dumps(report,ensure_ascii=False))


class MiniMaxH3PiH3DWDSampleEXPT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=cls.__name__,display_name="H3 pi-H3 · DWD 采样与画面 / DWD Sample (EXP/T8)",
            category=CATEGORY,is_experimental=True,
            description="末步取出 DWD 画面；AV latent 仍是采样器的原结果，用于续拍或 VAE 解码音轨。"
                        "不读全局缓存，不把像素编码成假续拍 latent。作者配方用 BasicGuider 和 Euler。",
            inputs=[io.Noise.Input("noise"),io.Guider.Input("guider"),io.Sampler.Input("sampler"),
                    io.Sigmas.Input("sigmas"),io.Latent.Input("latent_image")],
            outputs=[io.Latent.Output("samples"),io.Latent.Output("denoised"),io.Image.Output("images")])

    @classmethod
    def execute(cls,noise,guider,sampler,sigmas,latent_image):
        out,pixels=sample_with_pixels(lambda: SamplerCustomAdvanced.execute(noise,guider,sampler,sigmas,latent_image))
        return io.NodeOutput(out.result[0],out.result[1],pixels)


NODES = [MiniMaxH3PiH3SetupEXPT8,MiniMaxH3PiH3DWDSampleEXPT8]
