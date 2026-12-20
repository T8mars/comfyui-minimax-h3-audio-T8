"""Shot-local H3 locks and absolute-clock PCM delivery. Never modify a connected source."""
import json
import math
from fractions import Fraction

import torch
import comfy.nested_tensor
import comfy.utils

from .core import (AUDIO_LATENT_FPS, classify_h3_vae, encode_audio_once,
                   nested_av_parts, split_noise_masks, validate_audio)
from .timed_audio_latent import _mask_like
from .sampling import time_shift_sigma

MODES = ("lock_clean", "guide_only", "lock_noised_experimental")
# Native channel order, not the consumer device's speaker order.
LAYOUTS = {
    "3.0": "FL FR FC", "quad": "FL FR BL BR", "4.0": "FL FR FC BC",
    "5.0": "FL FR FC BL BR", "5.0(side)": "FL FR FC SL SR",
    "5.1": "FL FR FC LFE BL BR", "5.1(side)": "FL FR FC LFE SL SR",
    "7.0": "FL FR FC BL BR SL SR", "7.1": "FL FR FC LFE BL BR SL SR",
}


def stereo(audio, layout):
    wav, rate = validate_audio(audio)
    if layout == "mono_or_stereo":
        if wav.size(1) > 2:
            raise ValueError("AUDIO 没有可靠布局；请按来源选择声道排列，不会猜测或丢弃中置。")
        return audio, {"layout": layout, "passthrough": True}
    names = LAYOUTS.get(layout, "").split()
    if not names or wav.size(1) != len(names):
        raise ValueError(f"所选布局 {layout} 与输入 {wav.size(1)} 声道不一致")
    if not wav.is_floating_point() or rate <= 0:
        raise ValueError("下混需要浮点波形和正采样率")
    # Use the same gain on both sides. Each row's absolute weights sum to
    # one: a mono dialogue stem survives without boosting a full-scale mix.
    matrix = torch.tensor([[1 if label == "F"+side else
                            0 if label == "LFE" or label[-1] not in (side, "C")
                            else math.sqrt(.5) for label in names] for side in "LR"],
                          dtype=torch.float64)
    matrix /= matrix.sum(1, keepdim=True).max()
    mixed = (matrix.to(wav.device) @ wav.to(torch.float64)).to(wav.dtype)
    return {**audio, "waveform": mixed}, {"layout": layout, "channels": names,
        "matrix": matrix.tolist(), "lfe_included": False, "sample_rate": rate}


def _seconds(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError("时间必须是非负有限秒数")
    return Fraction(str(value))


def _ranges(text):
    rows = json.loads(text)
    if not isinstance(rows, list):
        raise ValueError("区间写作 [[0,1.2],[2,3]]；[] 表示不保留")
    ranges = []
    for index, row in enumerate(rows, 1):
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError(f"第 {index} 个区间需要起止秒数")
        start, end = map(_seconds, row)
        if start >= end:
            raise ValueError(f"第 {index} 个区间的结束必须晚于开始")
        ranges.append((start, end))
    return ranges


def _merge(rows):
    result = []
    for a, b in sorted(rows):
        if b <= a:
            continue
        if result and a <= result[-1][1]:
            result[-1][1] = max(result[-1][1], b)
        else:
            result.append([a, b])
    return result


def _slice(rows, offset, length):
    return _merge((max(0, a-offset), min(length, b-offset)) for a, b in rows)


def _with_noised_context(model, selected):
    # Wrap only the input presented to the denoiser. Core still applies the
    # unmodified clean anchor at X0; never resample noise or overwrite video.
    prior = model.get_model_object("scale_latent_inpaint")
    opts = model.model_options.get("transformer_options", {})
    sv, sa = (opts.get("minimax_h3_sigma_shift_"+k) for k in ("video", "audio"))
    if not callable(prior) or not all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in (sv, sa)):
        raise ValueError("带噪锁定需要接在双时钟设置的 MODEL 后，读取实际音画 shift 和 inpaint 方法")
    base = model.model
    active = selected.detach().to("cpu", copy=True)

    def inject(sigma, noise, latent_image, **kwargs):
        clean = prior(sigma=sigma, noise=noise, latent_image=latent_image, **kwargs)
        shapes = getattr(base, "latent_shapes", None)
        if not shapes or len(shapes) != 2 or tuple(shapes[1][1:]) != tuple(active.shape[1:]):
            raise ValueError("带噪锁定需要与本镜相同的音频 latent 形状")
        video, audio = comfy.utils.unpack_latents(clean, shapes)
        eps = comfy.utils.unpack_latents(noise, shapes)[1]
        sigma_v = sigma.reshape(-1, 1, 1, 1).to(device=audio.device, dtype=torch.float32)
        sigma_a = time_shift_sigma(sigma_v, sv, sa)
        # Native FLOW_AV carries the audio on the video clock. The previous
        # inpaint function has already rescaled the clean part for that clock.
        scale = getattr(base, "audio_scale", lambda: 1.)()
        noise_coeff = sigma_v if scale != 1.0 else sigma_a
        gain = getattr(base.model_sampling, "noise_scale", 1.)
        noised = (1 - sigma_a) * audio + noise_coeff * gain * eps
        output = torch.where(active.to(audio.device), noised.to(audio.dtype), audio)
        return comfy.utils.pack_latents([video, output])[0]

    patched = model.clone()
    patched.add_object_patch("scale_latent_inpaint", inject)
    return patched


def prepare(model, av_latent, source_audio, audio_vae, spans_json, shot_start_seconds=0.,
            mode="lock_clean", guide_denoise=.65):
    if mode not in MODES or not 0 <= guide_denoise <= 1:
        raise ValueError("请核对保音模式和引导区去噪强度")
    video, audio = nested_av_parts(av_latent)
    t = audio.shape[-1]
    start = _seconds(shot_start_seconds)
    fps = AUDIO_LATENT_FPS
    rows = _ranges(spans_json)
    intervals = _slice([(math.ceil((a-start)*fps), math.ceil((b-start)*fps))
                        for a, b in rows], 0, t)
    report = {"schema": "t8.audio_spans.v1", "mode": mode, "clock_hz": fps,
              "requested_count": len(rows), "shot_start_seconds": float(start),
              "local_rows": intervals, "absolute_seconds": [
                  [float(start+Fraction(i, fps)), float(start+Fraction(j, fps))] for i, j in intervals],
              "grid": "ceil_half_open_clipped_to_shot", "pcm_passthrough": False}
    if not intervals:
        return model, av_latent, {**report, "action": "empty_passthrough"}
    vm, am = split_noise_masks(av_latent, video, audio)
    cap = _mask_like(am, audio)
    region = torch.zeros(t, dtype=torch.bool, device=audio.device)
    for i, j in intervals:
        region[i:j] = True
    selected = region & (cap > 0)
    report["preserved_prior_locked_values"] = int((region & (cap == 0)).sum())
    if not selected.any():
        return model, av_latent, {**report, "action": "already_locked_passthrough"}
    wav, sr = validate_audio(source_audio)
    if sr <= 0 or wav.shape[1] > 2:
        raise ValueError("请先按正确布局下混至单声道或立体声，并核对采样率")
    if classify_h3_vae(audio_vae) != "audio":
        raise ValueError("需要音频 VAE")
    first, last = math.ceil(start * sr), math.ceil((start + Fraction(t, fps)) * sr)
    segment = wav[..., first:last]
    if math.ceil((start+Fraction(intervals[-1][1], fps))*sr) > wav.shape[-1] or not segment.numel():
        raise ValueError("锁定区超出原音长度；请缩短区间或使用全片母带")
    encoded = encode_audio_once(audio_vae, {**source_audio, "waveform": segment})
    if encoded.shape[:-1] != audio.shape[:-1] or encoded.shape[-1] < intervals[-1][1]:
        raise ValueError(f"音频 VAE 输出 {tuple(encoded.shape)} 不覆盖目标 {tuple(audio.shape)} 的选定区间")
    fitted = torch.nn.functional.pad(encoded[..., :t].to(audio), (0, max(0, t-encoded.size(-1))))
    weight = guide_denoise if mode == "guide_only" else 0.
    mask = torch.where(selected, cap.clamp_max(weight), cap)
    output = dict(av_latent)
    output["samples"] = comfy.nested_tensor.NestedTensor((video, torch.where(selected, fitted, audio)))
    output["noise_mask"] = comfy.nested_tensor.NestedTensor((_mask_like(vm, video), mask))
    if mode == "lock_noised_experimental":
        model = _with_noised_context(model, selected)
    return model, output, {**report, "action": "latent_only", "denoise_cap": weight,
                           "encoded_rows": int(encoded.shape[-1]), "source_offset_samples": first}


def deliver(generated, spans_json, shot_start_seconds=0., source_audio=None, music=None,
            music_start_seconds=0., music_stop_seconds=0., music_gain=.2, fade_ms=10.):
    """PCM splice on an absolute clock. Fades are outside, never inside, the requested holds."""
    wav, sr = validate_audio(generated)
    if sr <= 0 or not wav.is_floating_point():
        raise ValueError("成片需要浮点波形和正采样率")
    if not math.isfinite(music_gain) or not 0 <= music_gain <= 1:
        raise ValueError("背景音乐增益需要 0–1")
    offset = math.ceil(_seconds(shot_start_seconds)*sr)
    fade = math.ceil(_seconds(fade_ms)*sr/1000)
    end = offset + wav.shape[-1]
    ranges = _merge((math.ceil(a*sr), math.ceil(b*sr)) for a, b in _ranges(spans_json))
    local = _slice(ranges, offset, end-offset)
    info = {"schema": "t8.span_master.v1", "sample_rate": sr, "absolute_sample_start": offset,
            "local_pcm_intervals": local, "music_samples": None, "outside_fade_samples": fade,
            "scope": "PCM_before_codec", "exact_samples": 0}

    def compatible(item, name):
        tensor, rate = validate_audio(item, name)
        if rate != sr or tensor.shape[:-1] != wav.shape[:-1] or tensor.dtype != wav.dtype:
            raise ValueError(f"{name} 必须与成片同采样率、声道和精度；保原声不会隐式重采样")
        return tensor

    out = wav
    if music is not None and music_gain:
        bg = compatible(music, "背景音乐")
        origin, stop = math.ceil(_seconds(music_start_seconds)*sr), math.ceil(_seconds(music_stop_seconds)*sr)
        if stop and stop <= origin:
            raise ValueError("音乐停止位置必须晚于开始位置；0 表示到原曲结尾")
        limit = min(origin+bg.size(-1), stop or origin+bg.size(-1))
        lo, hi = max(offset, origin), min(end, limit)
        if lo < hi:
            out = wav.clone()
            sound = bg[..., lo-origin:hi-origin].to(wav.device)
            if fade:
                ticks = torch.arange(lo, hi, device=wav.device, dtype=torch.int64)
                distance = torch.minimum(ticks-origin, limit-1-ticks)
                envelope = torch.sin(distance.clamp_max(fade).double()*(math.pi/(2*fade))).square()
                sound = sound * envelope.to(wav.dtype)
            out[..., lo-offset:hi-offset].add_(sound, alpha=music_gain)
            info["music_samples"] = [lo-origin, hi-origin]
    relevant = [(a, b) for a, b in ranges if a-fade < end and b+fade > offset]
    if relevant:
        src = compatible(source_audio, "全片原声")
        if any(offset+b > src.size(-1) for a, b in local):
            raise ValueError("保留段超出原声范围；未补零、未缩短")
        if out is wav:
            out = wav.clone()
        if fade:
            # A single maximum envelope avoids double mixing when two fades overlap.
            size = max(0, min(end, src.size(-1))-offset)
            weights = torch.zeros(size, device=wav.device, dtype=wav.dtype)
            for a, b in relevant:
                for left, right, edge in ((a-fade, a, a), (b, b+fade, b-1)):
                    lo, hi = max(offset, left), min(offset+size, right)
                    if hi <= lo:
                        continue
                    distance = (torch.arange(lo, hi, device=wav.device, dtype=torch.int64)-edge).abs()
                    value = torch.cos(distance.double()*(math.pi/(2*fade))).square()
                    part = weights[lo-offset:hi-offset]
                    torch.maximum(part, value.to(wav.dtype), out=part)
            if size:
                mixed = out[..., :size]
                mixed.lerp_(src[..., offset:offset+size].to(wav.device), weights)
        for a, b in local:
            out[..., a:b].copy_(src[..., offset+a:offset+b])
            info["exact_samples"] += b-a
    if out is wav:
        return generated, {**info, "action": "empty_passthrough"}
    info["peak"] = float(out.abs().amax())
    if not math.isfinite(info["peak"]):
        raise ValueError("混音出现非有限振幅，请检查音轨")
    info["above_full_scale"] = info["peak"] > 1.
    return {**generated, "waveform": out}, info
