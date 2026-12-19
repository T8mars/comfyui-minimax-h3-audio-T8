"""T8 clip, guidance and model routing. No optional ML imports at registration."""
from fractions import Fraction
import json
import math
from numbers import Real
from pathlib import Path
import re
import threading

import folder_paths
import torch
import torch.nn.functional as F

MODES = ("A · 文字换景", "B · 背景参考图", "C · 编辑关键帧")
MEMORY = ("auto", "ultra_low_vram", "low_vram", "offload_dit", "resident")
LOCK = threading.Lock()


def directories(categories, marker):
    """Resolve only indexed choices, including extra_model_paths and flat layouts."""
    results = {}
    for category in categories:
        roots = []
        try:
            roots.extend(folder_paths.get_folder_paths(category))
        except KeyError:
            pass
        roots.append(Path(folder_paths.models_dir) / category)
        for root in map(Path, roots):
            if not root.is_dir():
                continue
            try:
                candidates = [root, *sorted(root.iterdir())]
            except OSError:
                continue
            for child in candidates:
                if not (child / marker).is_file() or child in results.values():
                    continue
                label = child.name
                index = 2
                while label in results:
                    label = f"{child.name} ({index})"
                    index += 1
                results[label] = child
    return results


def bundles():
    return directories(("moback",), "query_contract.json")


def encoders():
    return directories(("text_encoders", "LLM"), "video_preprocessor_config.json")


def locate(options, key, hint):
    if key not in options:
        raise FileNotFoundError(f"找不到 {key}。请检查 {hint} 后刷新模型列表。")
    return options[key]


def load(bundle, qwen, vae, high=None, low=None):
    base = locate(bundles(), bundle, "models/moback/<目录>/query_contract.json")
    vl = locate(encoders(), qwen, "models/text_encoders 或 models/LLM 里的完整 Qwen3-VL 文件夹")
    vae_file = Path(folder_paths.get_full_path_or_raise("vae", vae))
    for p in (base / "query_ema.safetensors", vl / "config.json"):
        if not p.is_file():
            raise FileNotFoundError(f"缺少文件：{p}")
    if json.loads((base / "query_contract.json").read_text(encoding="utf-8")).get("conditioning_mode") != "query":
        raise ValueError("MoBack-Turbo 需要 query 条件文件。")
    try:
        from .moback_vendor.runtime import MoBackModelSpec
        from .moback_vendor.moback_core.models.loading import resolve_turbo_experts
    except ImportError as error:
        raise ImportError(f"MoBack 可选依赖未就绪，请检查 requirements-moback.txt：{error}") from error
    if bool(high) != bool(low):
        raise ValueError("手选模式须同时选择高噪和低噪专家。")
    if high:
        hi, lo = [Path(folder_paths.get_full_path_or_raise("diffusion_models", f)) for f in (high, low)]
        hl = ll = None
    else:
        hi, lo, hl, ll = resolve_turbo_experts(base)
    if hi.resolve() == lo.resolve():
        raise ValueError("高噪和低噪需要两个不同的专家文件。")
    for p in (hl, ll):
        if p is not None and not p.is_file():
            raise FileNotFoundError(f"分片模型需要 Turbo 适配器：{p}")
    return MoBackModelSpec(hi, lo, hl, ll, base, vl, vae_file, cache_models=False)


def indices(text):
    if not text.strip():
        return []
    fields = text.replace("，", ",").split(",")
    if not all(re.fullmatch(r"[0-9]+", v.strip()) for v in fields):
        raise ValueError("帧号从 0 开始，使用逗号分隔，如 0,24,48。")
    ids = list(map(int, fields))
    if len(ids) > 3 or len(set(ids)) != len(ids):
        raise ValueError("请填写 1–3 个互不重复的帧号。")
    return ids


def rgb(images, name):
    if (not torch.is_tensor(images) or images.ndim != 4 or images.shape[-1] not in (3, 4)
            or min(images.shape) < 1 or not images.is_floating_point()):
        raise ValueError(f"{name} 应为非空浮点 IMAGE 批次 [帧, 高, 宽, RGB(A)]。")
    return images[..., :3]


def checked_media(tensor, name, dim=0):
    """Bound the temporary isfinite mask; check only samples selected for this operation."""
    width = max(1, tensor.numel() // tensor.size(dim))
    for part in tensor.split(max(1, 4194304 // width), dim=dim):
        if not torch.isfinite(part).all():
            raise ValueError(f"{name} 选段含非有限值 (NaN/Inf)，请检查输入。")
    return tensor


def source(video, images, audio, fps):
    if (video is None) == (images is None):
        raise ValueError("video 和 images 必须且只能接一个。")
    if video is not None:
        if audio is not None:
            raise ValueError("video 自带音轨；外接 audio 时请改用 images 输入。")
        components = video.get_components()
        images, fps, audio = components.images, components.frame_rate, components.audio
    if not isinstance(fps, Real) or isinstance(fps, bool) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("帧率必须是大于 0 的有限数值。")
    rate = fps if isinstance(fps, Fraction) else Fraction(float(fps)).limit_denominator(1000000)
    if rate <= 0:
        raise ValueError("原片帧率过低，请检查 fps。")
    return rgb(images, "原片"), rate, audio


def audio_segment(audio, fps, start, span):
    if audio is None:
        return None
    if not isinstance(audio, dict):
        raise ValueError("需要含 sample_rate 和 waveform 的 AUDIO。")
    sr, wave = audio.get("sample_rate"), audio.get("waveform")
    if (not isinstance(sr, Real) or isinstance(sr, bool) or not math.isfinite(sr)
            or sr < 1 or int(sr) != sr):
        raise ValueError("音频采样率 sample_rate 必须为正整数。")
    sr = int(sr)
    if (not torch.is_tensor(wave) or not wave.is_floating_point()
            or wave.ndim != 3 or wave.shape[0] != 1 or not wave.shape[1]):
        raise ValueError("需要一条 [1, 声道, 采样点] 的浮点音轨。")
    a, b = (round(i * sr / fps) for i in (start, start + span))
    wave = wave[..., a:b]
    if not wave.shape[-1]:
        return None
    checked_media(wave, "音轨", dim=-1)
    return dict(audio, sample_rate=sr, waveform=wave.contiguous())


def prepare(mode, prompt, frames, start, count, stride, refs, anchors, fit):
    if mode not in MODES or not prompt.strip():
        raise ValueError("请选择引导模式并填写换景指令。")
    if start < 0 or start >= len(frames) or count < 0 or stride <= 0:
        raise ValueError("起点、取帧数或帧间隔不正确。")
    count = count or (len(frames) - 1 - start) // stride + 1
    last = start + (count - 1) * stride
    if last >= len(frames):
        raise ValueError(f"请求到第 {last} 帧，原片末帧是 {len(frames)-1}。取帧数设为 0 可处理余下全部。")
    clip = checked_media(frames[start:last+1:stride].detach().cpu(), "原片")
    task = mode[0]
    ids = indices(anchors)
    if task == "A":
        if refs is not None or ids:
            raise ValueError("文字模式无需参考图和帧号，请断开参考图并清空帧号。")
    else:
        refs = rgb(refs, "背景参考图" if task == "B" else "编辑关键帧").detach().cpu()
        checked_media(refs, "参考图")
        if not ids and len(refs) == 1:
            ids = [start]
        if len(ids) != len(refs):
            raise ValueError("请按参考图批次顺序，一张图对应一个原片帧号（1–3 张）。")
        if any(not start <= i <= last or (i-start) % stride for i in ids):
            raise ValueError(f"锚点必须落在原片 {start}–{last}，每 {stride} 帧采一帧。")
        if refs.shape[1:3] != clip.shape[1:3]:
            if fit != "resize":
                raise ValueError("参考图与原片尺寸不一致。请调整参考图或选择 resize 对齐。")
            refs = F.interpolate(refs.movedim(-1, 1).float(), size=clip.shape[1:3],
                                 mode="bilinear", align_corners=False, antialias=True).movedim(1, -1)
    for kind, idx in re.findall(r"<(Video|Picture)\s+(\d+)>", prompt, re.I):
        if not 1 <= int(idx) <= (1 if kind.lower() == "video" else len(ids)):
            raise ValueError(f"提示词引用的 <{kind} {idx}> 没有对应素材。")
    pad = (1 - count) % 4
    if pad:
        clip = torch.cat((clip, clip[-1:].expand(pad, -1, -1, -1)))
    return clip, refs, [(i-start)//stride for i in ids], count


def infer(spec, **kwargs):
    from comfy import model_management as mm
    from .moback_vendor import runtime
    device = mm.get_torch_device()
    if device.type != "cuda":
        raise RuntimeError("MoBack-Turbo 需要支持 BF16 的 CUDA GPU。")
    with LOCK, torch.cuda.device(device):
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError(f"MoBack-Turbo 需要支持 BF16 的 CUDA GPU，当前设备：{device}。")
        try:
            return runtime.run_moback_edit(spec, device=device, **kwargs)
        finally:
            runtime.MODEL_CACHE.clear()
            mm.soft_empty_cache()
