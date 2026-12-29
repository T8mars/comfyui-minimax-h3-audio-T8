"""EverWorld Omni Turbo: keep Core's MiniMax H3 AV path, only select the recipe."""
from dataclasses import dataclass
import json

from comfy_api.latest import io

CATEGORY = "T8/MiniMax H3/EverWorld Omni"
STAGE = io.Custom("T8_EVERWORLD_STAGE")
# Already shifted. All five published ComfyUI examples use these exact decimals.
TURBO = (1.0, 0.972972973, 0.923076923, 0.8, 0.571428571, 0.333333333, 0.0)


class MiniMaxH3EverWorldTurboT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=cls.__name__, display_name="H3 EverWorld Omni · Turbo 6步 + 二采 (T8)",
            category=CATEGORY,
            description="Turbo 专用 LCM + 已移位 Sigma。BasicGuider，默认 6+2。无需另加加速 LoRA。"
                        "一采用完整曲线，放大后二采用尾段；不修改模型或已有补丁。",
            inputs=[io.Int.Input("refine_steps", default=2, min=1, max=6,
                                 tooltip="二采使用原始曲线最后 N 步，不影响一采。")],
            outputs=[io.Sampler.Output("sampler"), io.Sigmas.Output("sigmas"),
                     io.Sigmas.Output("refine_sigmas"), io.String.Output("report_json")],
        )

    @classmethod
    def execute(cls, refine_steps):
        import comfy.samplers
        import torch

        if type(refine_steps) is not int or not 1 <= refine_steps < len(TURBO):
            raise ValueError("refine_steps must select 1 to 6 transitions from the Turbo curve")
        sigmas = torch.tensor(TURBO, dtype=torch.float32, device="cpu")
        tail = sigmas[-refine_steps - 1:].clone()
        report = {"recipe": "EverWorld Omni 1.0 Turbo", "sampler": "lcm",
                  "sigmas": TURBO, "refine_sigmas": TURBO[-refine_steps - 1:],
                  "refine_steps": refine_steps, "refine_source": "T8 tail; not an official second pass"}
        return io.NodeOutput(comfy.samplers.sampler_object("lcm"), sigmas, tail, json.dumps(report))


@dataclass(frozen=True)
class _Stage:
    positive: list
    video_vae: object
    anchors: tuple
    video_t: int
    audio_shape: tuple


def _refs(name, port, maximum):
    return io.Autogrow.Input(name + "s", optional=True, template=io.Autogrow.TemplatePrefix(
        input=port.Input(name), prefix=name + "_", min=0, max=maximum))


def _ordered(group):
    # Graph JSON ordering is not an ordinal. Keep indexed video/audio keys paired.
    return {k: group[k] for k in sorted(group or {}, key=lambda k: int(k.rsplit("_", 1)[1]))
            if group[k] is not None}


def _parts(latent):
    value = latent["samples"]
    if not getattr(value, "is_nested", False) or len(value.tensors) != 2:
        raise ValueError("EverWorld requires a joint H3 video + audio latent")
    video, audio = value.tensors
    if video.ndim != 5 or video.shape[1] != 24 or audio.ndim != 4 or audio.shape[1:3] != (32, 2):
        raise ValueError("Expected H3 VIDEO [B,24,T,H,W] and AUDIO [B,32,2,T]")
    return video, audio


class MiniMaxH3EverWorldConditioningT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=cls.__name__, display_name="H3 EverWorld Omni · 全任务条件 (T8)",
            category=CATEGORY,
            description="按连线自动选择文生、首帧、尾帧、首尾、多参考或组合。组合时首尾不占 "
                        "<Picture i> 编号，第一张参考图仍为 <Picture 1>。普通提示词，无需 Relay。",
            inputs=[
                io.Clip.Input("clip"), io.Vae.Input("video_vae"), io.Vae.Input("audio_vae"),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.Int.Input("width", default=896, min=32, max=16384, step=32),
                io.Int.Input("height", default=512, min=32, max=16384, step=32),
                io.Int.Input("length", default=124, min=5, max=3600, step=17,
                             tooltip="24 fps，帧数按原生 H3 对齐至 5 + 17n。"),
                io.Combo.Input("ref_image_size", options=["match", "max"], default="match"),
                io.Image.Input("first_frame", optional=True),
                io.Image.Input("last_frame", optional=True),
                _refs("ref_image", io.Image, 9), _refs("ref_video", io.Image, 3),
                _refs("ref_video_audio", io.Audio, 3), _refs("ref_audio", io.Audio, 3),
            ],
            outputs=[io.Conditioning.Output("positive"), io.Latent.Output("av_latent"),
                     STAGE.Output("stage"), io.String.Output("task")],
        )

    @classmethod
    def execute(cls, clip, video_vae, audio_vae, prompt, width, height, length,
                ref_image_size="match", first_frame=None, last_frame=None, ref_images=None,
                ref_videos=None, ref_video_audios=None, ref_audios=None):
        from comfy_extras import nodes_minimax_h3 as core

        if width % 32 or height % 32 or min(width, height) < 32:
            raise ValueError("H3 width and height must be positive multiples of 32")
        images, videos, tracks, voices = map(_ordered, (ref_images, ref_videos, ref_video_audios, ref_audios))
        for key in tracks:
            if key.replace("ref_video_audio_", "ref_video_") not in videos:
                raise ValueError(f"{key} needs a reference video with the same index")
        first = None if first_frame is None else first_frame[:1]
        last = None if last_frame is None else last_frame[:1]
        anchors = []
        if images or videos or voices:
            positive, latent = core.MiniMaxH3ReferenceToVideo.execute(
                clip=clip, prompt=prompt, width=width, height=height, length=length,
                ref_image_size=ref_image_size, vae=video_vae, audio_vae=audio_vae,
                ref_images=images, ref_videos=videos, ref_video_audios=tracks, ref_audios=voices,
            ).result
            for index, frame in ((0, first), (-1, last)):
                if frame is not None:
                    positive, = core.MiniMaxH3AddGuide.execute(
                        positive=positive, latent=latent, frame_idx=index, vae=video_vae, image=frame,
                    ).result
                    anchors.append((frame, "center"))
            task = "Compose2VA" if anchors else "Ref2VA"
        else:
            positive, latent = core.MiniMaxH3ImageToVideo.execute(
                clip=clip, vae=video_vae, prompt=prompt, width=width, height=height, length=length,
                first_frame=first, last_frame=last,
            ).result
            if first is not None:
                anchors.append((first, "disabled"))
            if last is not None:
                anchors.append((last, "center"))
            task = ("T2VA", "I2VA", "L2VA", "FL2VA")[(first is not None) + 2 * (last is not None)]
        video, audio = _parts(latent)
        stage = _Stage(positive, video_vae, tuple(anchors), video.shape[2], tuple(audio.shape))
        return io.NodeOutput(positive, latent, stage, task)


class MiniMaxH3EverWorldRefineT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=cls.__name__, display_name="H3 EverWorld Omni · 二采条件对齐 (T8)",
            category=CATEGORY,
            description="连接全任务条件的 stage 和 3D 潜空间放大后的 AV。只按放大尺寸重编码首尾锚点，"
                        "复用原参考和文本，音频随二采共同去噪。",
            inputs=[STAGE.Input("stage"), io.Latent.Input("upscaled")],
            outputs=[io.Conditioning.Output("positive"), io.Latent.Output("av_latent")],
        )

    @classmethod
    def execute(cls, stage, upscaled):
        import comfy.utils

        video, audio = _parts(upscaled)
        if video.shape[2] != stage.video_t or tuple(audio.shape) != stage.audio_shape:
            raise ValueError("The upscale must keep the first pass video duration and audio shape")
        if not stage.anchors:
            return io.NodeOutput(stage.positive, upscaled)
        height, width = video.shape[-2] * 16, video.shape[-1] * 16
        encoded = []
        for frame, crop in stage.anchors:
            rgb = comfy.utils.common_upscale(frame[..., :3].movedim(-1, 1), width, height, "lanczos", crop)
            encoded.append(stage.video_vae.encode(rgb.movedim(1, -1)))
        positive = []
        for tokens, info in stage.positive:
            originals = info.get("minimax_keyframes", ())
            if len(originals) != len(encoded):
                raise ValueError("Original keyframe count does not match the source anchors")
            frames = [dict(keyframe, latent=value) for keyframe, value in zip(originals, encoded)]
            positive.append([tokens, dict(info, minimax_keyframes=frames)])
        return io.NodeOutput(positive, upscaled)


NODES = [MiniMaxH3EverWorldTurboT8, MiniMaxH3EverWorldConditioningT8, MiniMaxH3EverWorldRefineT8]
