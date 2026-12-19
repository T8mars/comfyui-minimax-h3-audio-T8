"""Optional MoBack video postprocessing, independent of H3 sampling and LoRAs."""
import ast
import inspect
import json
from textwrap import dedent

import folder_paths
import torch
from comfy_api.latest import io

from . import moback as mb

MODEL = io.Custom("T8_MOBACK_MODEL")
CATEGORY = "T8/MiniMax H3/Video/MoBack"
AUTO = "(bundle)"


def choices(name, items, preferred):
    values = list(items) or [preferred]
    return io.Combo.Input(name, options=values, default=preferred if preferred in values else values[0])


def _check_export(factory, rate, audio):
    # SaveVideo's native writer constructs a milliframe-rate fraction for PyAV.
    if round(rate * 1000) == 0:
        raise ValueError("输出帧率在 Save Video 中会舍入为 0，请减小 stride 或检查原始 fps。")
    if audio is None or audio["waveform"].shape[1] in (1, 2, 6):
        return
    # Some Core versions force every other layout to stereo without remapping
    # the samples. Do not reject unrecognized writers or silently downmix.
    try:
        writer = ast.parse(dedent(inspect.getsource(factory.save_to)))
    except (AttributeError, OSError, TypeError, SyntaxError):
        return
    fallback = ast.parse(
        '{1: "mono", 2: "stereo", 6: "5.1"}.get(waveform.shape[0], "stereo")', mode="eval").body
    if any(ast.dump(x) == ast.dump(fallback) for x in ast.walk(writer) if isinstance(x, ast.Call)):
        channels = audio["waveform"].shape[1]
        raise ValueError(
            f"当前 ComfyUI Save Video 无法封装 {channels} 声道原音，支持单声道、双声道或 5.1。"
            "请用 Get Video Components 拆出 images 换景，再用支持原声道的编码器单独合成音频。")


def _video_output(factory, components):
    # H.264 yuv420p requires even dimensions. Prefer full chroma on odd
    # canvases; only pad the VIDEO on older Core without this API.
    images = components.images
    h, w = images.shape[1:3]
    if h % 2 or w % 2:
        if "chroma_subsampling" in inspect.signature(factory).parameters:
            return factory(components, chroma_subsampling="444")
        components.images = torch.nn.functional.pad(
            images.movedim(-1, 1), (0, w % 2, 0, h % 2), mode="replicate").movedim(1, -1)
    return factory(components)


class MiniMaxH3MoBackLoaderT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=cls.__name__, display_name="MoBack · 换景模型 / Turbo Loader (T8)",
            category=CATEGORY,
            description="独立视频后处理，不接 H3 MODEL。默认读取 models/moback/MoBack-Turbo 里的专家和 Query。"
                        "也可成对指定 diffusion_models 中已合并 Turbo 的高低噪专家。",
            inputs=[choices("bundle", mb.bundles(), "MoBack-Turbo"),
                    choices("qwen", mb.encoders(), "Qwen3-VL-8B-Instruct"),
                    choices("vae", folder_paths.get_filename_list("vae"), "Wan2.1_VAE.pth"),
                    choices("high", [AUTO, *folder_paths.get_filename_list("diffusion_models")], AUTO),
                    choices("low", [AUTO, *folder_paths.get_filename_list("diffusion_models")], AUTO)],
            outputs=[MODEL.Output("moback_model")])

    @classmethod
    def execute(cls, bundle, qwen, vae, high=AUTO, low=AUTO):
        return io.NodeOutput(mb.load(bundle, qwen, vae,
                                     None if high == AUTO else high, None if low == AUTO else low))


class MiniMaxH3MoBackAnchorsT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=cls.__name__, display_name="MoBack · 提取关键帧 / Extract Frames (T8)",
            category=CATEGORY,
            description="从原片提取 1–3 帧，先编辑完整画面，再按原顺序接入 C 模式。帧号从 0 开始。",
            inputs=[io.String.Input("anchor_frames", default="0"),
                    io.Video.Input("video", optional=True), io.Image.Input("images", optional=True)],
            outputs=[io.Image.Output("frames"), io.String.Output("anchor_frames")])

    @classmethod
    def execute(cls, anchor_frames="0", video=None, images=None):
        frames, _, _ = mb.source(video, images, None, 24)
        ids = mb.indices(anchor_frames)
        if not ids or max(ids) >= len(frames):
            raise ValueError(f"请填 1–3 个原片帧号，范围 0–{len(frames)-1}。")
        return io.NodeOutput(mb.checked_media(frames[ids], "提取帧"), ",".join(map(str, ids)))


class MiniMaxH3MoBackEditT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=cls.__name__, display_name="MoBack · 视频换景与重打光 / 4-Step Turbo (T8)",
            category=CATEGORY,
            description="接 VIDEO 或 H3 解码 IMAGE 批次。A 仅文字；B 接背景图；C 接含主体的已编辑整帧。"
                        "一次处理一个镜头，原音按时间裁取，不重新生成。长片建议先分镜。",
            inputs=[MODEL.Input("moback_model"),
                    io.Combo.Input("mode", options=list(mb.MODES)),
                    io.String.Input("prompt", multiline=True,
                                    default="Replace the background with a sunlit garden. Preserve the subject and motion."),
                    io.Int.Input("seed", default=42, min=0, max=0xffffffffffffffff, control_after_generate=True),
                    io.Int.Input("num_frames", default=0, min=0, max=2147483647,
                                 tooltip="0 = 余下全片。非 4n+1 时只在内部补末帧，返回原请求长度。"),
                    io.Int.Input("start", default=0, min=0, max=2147483647),
                    io.Int.Input("stride", default=1, min=1, max=2147483647),
                    io.String.Input("anchor_frames", default="",
                                    tooltip="原片帧号（从 0 开始），按图片顺序填写，如 0,24,48。单图留空绑定起点。"),
                    io.Combo.Input("reference_fit", options=["strict", "resize"]),
                    io.Combo.Input("resolution", options=["original", "max_side", "fixed"]),
                    io.Int.Input("max_side", default=896, min=16, max=16384, step=16),
                    io.Int.Input("width", default=864, min=16, max=16384, step=16),
                    io.Int.Input("height", default=480, min=16, max=16384, step=16),
                    io.Combo.Input("memory", options=list(mb.MEMORY)),
                    io.Combo.Input("attention", options=["auto", "pytorch", "triton"]),
                    io.Float.Input("fps", default=24.0, min=0.001, max=1000.0, step=0.001,
                                   tooltip="仅 IMAGE 批次使用，VIDEO 读取片源帧率。"),
                    io.Video.Input("video", optional=True), io.Image.Input("images", optional=True),
                    io.Image.Input("reference_images", optional=True),
                    io.Audio.Input("audio", optional=True, tooltip="仅用于 IMAGE 批次。")],
            outputs=[io.Video.Output("video"), io.Image.Output("images"), io.Float.Output("fps"),
                     io.String.Output("report_json")])

    @classmethod
    def execute(cls, moback_model, mode, prompt, seed=42, num_frames=0, start=0, stride=1,
                anchor_frames="", reference_fit="strict", resolution="original", max_side=896,
                width=864, height=480, memory="auto", attention="auto", fps=24.0,
                video=None, images=None, reference_images=None, audio=None):
        from comfy_api.latest import InputImpl, Types
        frames, rate, sound = mb.source(video, images, audio, fps)
        clip, refs, anchors, count = mb.prepare(mode, prompt, frames, start, num_frames,
                                               stride, reference_images, anchor_frames, reference_fit)
        span = min(len(frames) - start, count * stride)
        sound = mb.audio_segment(sound, rate, start, span)
        output_rate = rate / stride
        _check_export(InputImpl.VideoFromComponents, output_rate, sound)
        result = mb.infer(moback_model, source_frames=clip, fps=float(output_rate),
                          task=mode[0], prompt=prompt, seed=seed, reference_frames=refs,
                          anchor_local_indices=anchors, resolution_mode=resolution,
                          max_side=max_side, width=width, height=height, memory_mode=memory,
                          offload_vae_cache=False, attention_backend=attention)
        if (not torch.is_tensor(result) or not result.is_floating_point()
                or result.ndim != 4 or result.shape[-1] != 3 or min(result.shape) < 1
                or len(result) != len(clip)):
            raise RuntimeError("MoBack 输出帧数或格式不符，应为非空浮点 RGB 帧序列 [T,H,W,3]。")
        size = tuple(result.shape[1:3])
        if ((resolution == "original" and size != tuple(clip.shape[1:3]))
                or (resolution == "fixed" and size != (height, width))
                or (resolution == "max_side" and max(size) > max_side)):
            raise RuntimeError(f"MoBack 输出尺寸 {size} 与 {resolution} 设置不符。")
        if not torch.isfinite(torch.stack(torch.aminmax(result))).all():
            raise RuntimeError("MoBack 输出含非有限值，未生成替代片段。")
        result = result[:count]
        components = Types.VideoComponents(images=result, frame_rate=output_rate, audio=sound)
        output = _video_output(InputImpl.VideoFromComponents, components)
        report = dict(task=mode[0], expert_steps=["high", "high", "low", "low"],
                      high=moback_model.high_path.name, low=moback_model.low_path.name,
                      seed=seed, fps=str(output_rate), audio=sound is not None, start=start,
                      stride=stride, frames=count, pad=len(clip)-count, local_anchors=anchors,
                      tail_hold_seconds=float((count * stride - span) / rate),
                      audio_samples=sound["waveform"].shape[-1] if sound else 0,
                      video_width=components.images.shape[2], video_height=components.images.shape[1],
                      width=result.shape[2], height=result.shape[1], memory_requested=memory,
                      attention_requested=attention)
        return io.NodeOutput(output, result, float(output_rate), json.dumps(report, ensure_ascii=False))


NODES = [MiniMaxH3MoBackLoaderT8, MiniMaxH3MoBackAnchorsT8, MiniMaxH3MoBackEditT8]
