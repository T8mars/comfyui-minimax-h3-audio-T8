"""One explicit H3 recipe for both Tela transports. Never serialize a Comfy MODEL."""
from __future__ import annotations

import base64
import hashlib
import math
import re
from ctypes import c_float
from dataclasses import dataclass, replace

from . import tela_media
from .tela_resources import Policy

SAMPLERS = ["inherit", "lcm", "euler", "piflow", "res_multistep", "res_2s", "er_sde",
            "euler_ancestral", "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_3m_sde"]
STEP_CACHE = ["inherit", "off", "liteca", "reuse", "tea", "taylor", "reuse+tea", "reuse+taylor"]
QUANT = {"dit": ["inherit", "int8", "w4a8", "w4a4", "bf16", "nvfp4", "nvfp4a8"],
         "text": ["inherit", "int8", "int4", "w4a8", "w4a16", "bf16", "nvfp4", "nvfp4a8"],
         "attn": ["inherit", "fp4", "fp8", "int8"], "vae": ["inherit", "fp16", "int8"]}
PIKA_KNOTS = "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0"
MIME = {"png": "image/png", "wav": "audio/wav", "mp4": "video/mp4"}
SWITCH = ["inherit", "on", "off"]


def asset(name, field):
    if (not isinstance(name, str) or not name.strip() or name != name.strip()
            or name in (".", "..") or name.startswith(("-", "@")) or name.endswith(".")
            or re.search(r'[\\/<>:"|?*\x00-\x1f]', name)):
        raise ValueError(f"{field} 请填写模型目录中的文件名或 ID，不是路径或命令行选项。")
    return name


def _number(x, field):
    if type(x) not in (int, float) or (type(x) is float and not math.isfinite(x)):
        raise ValueError(f"Invalid {field}")
    return x


def _file_id(name, field):
    """Identifiers for a dropdown item, never an absolute host path in the HTTP recipe."""
    if not isinstance(name, str):
        raise ValueError(f"Invalid {field}")
    return "/".join(asset(part, field) for part in name.replace("\\", "/").split("/"))


def _ordered(group):
    if not group:
        return {}
    return {int(key.rsplit("_", 1)[-1]): value for key, value in group.items() if value is not None}


def _direct_media(images, videos, tracks, audio):
    for _, image in sorted(_ordered(images).items()):
        yield from references(image=image)
    sources, paired = _ordered(videos), _ordered(tracks)
    if paired.keys() - sources.keys():
        raise ValueError("参考视频原声缺少同编号视频。单独的声音请接 ref_audio。")
    for i, video in sorted(sources.items()):
        if i in paired or not hasattr(video, "save_to"):
            from fractions import Fraction
            from comfy_api.latest import InputImpl, Types
            rate = Fraction(24, 1)
            if hasattr(video, "get_components"):
                components = video.get_components()
                video, rate = components.images, components.frame_rate
            if getattr(video, "ndim", None) != 4 or not len(video):
                raise ValueError("参考视频需要 VIDEO 或 24 fps 的 IMAGE 帧批次。")
            video = InputImpl.VideoFromComponents(
                Types.VideoComponents(images=video, frame_rate=rate, audio=paired.get(i)))
        yield from references(video=video)
    for _, sound in sorted(_ordered(audio).items()):
        yield from references(audio=sound)


@dataclass(frozen=True)
class Lora:
    name: str
    strength: float
    placement: str
    registered: bool = False

    def spec(self):
        name = (_file_id if self.registered else asset)(self.name, "LoRA")
        if name.lower() in ("none", "off") or self.placement not in ("fold", "branch", "ref"):
            raise ValueError("Invalid LoRA or placement; use the explicit reset option to clear LoRAs")
        return f"{name}:{_number(self.strength, 'strength')}:{self.placement}"


def _schedule_values(text, separator, field):
    # Tela parses these as floats. Check ordering at its precision, but send the
    # original tokens unchanged (including valid decimals/exponents and tails).
    parts = [v.strip() for v in text.split(separator)] if isinstance(text, str) else []
    if len(parts) < 2 or not all(re.fullmatch(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", v)
                                 for v in parts):
        raise ValueError(f"{field} 格式错误，请用 {separator} 分隔数字。")
    values = [c_float(float(v)).value for v in parts]
    if field == "shift":
        if len(values) != 2 or not all(math.isfinite(x) and x > 0 for x in values):
            raise ValueError("shift 需要两个正数，格式为 视频/音频，例如 12/3。")
    elif not all(1 >= a > b >= 0 for a, b in zip(values, values[1:])):
        raise ValueError("knots 需要在 [0, 1] 内严格递减，不能有重复值（按引擎单精度判断）。")
    return separator.join(parts)


@dataclass(frozen=True)
class Options:
    sampler: str = "inherit"
    shift: str = ""
    knots: str = ""
    spark: str = "inherit"
    spark_topk: float = 0.0
    spark_warmup: float = -1.0
    step_cache: str = "inherit"
    spectral: str = "inherit"
    ref_cache: str = "inherit"
    ref_tokens: str = "inherit"
    upscaler: str = ""
    split: str = ""
    high_size: str = ""
    reset_loras: bool = False
    dit: str = "inherit"
    text: str = "inherit"
    attn: str = "inherit"
    vae: str = "inherit"
    # Split continues one schedule; refine completes it, then starts a new pass.
    denoise: float | None = None
    refine_steps: int = 0
    stage2_sampler: str = "inherit"
    split_sigma: float = 0.
    stage2_spark_warmup: float = -1.
    resources: Policy | None = None  # job policy, never part of an engine sampling recipe

    scale: float | None = None
    registered_upscaler: bool = False

    def for_size(self, width, height):
        if self.scale is None:
            return self
        factor = _number(self.scale, "scale")
        if factor <= 0 or factor > 2048 or self.high_size:
            raise ValueError("倍率需要在 (0, 2048] 内，且不能同时指定固定目标。")

        def align(edge):
            # Half-up to match the canvas; never let a positive edge collapse to zero.
            return 32 * max(1, math.floor(edge * factor / 32 + .5))

        w, h = align(width), align(height)
        if max(w, h) > 65536:
            raise ValueError(f"放大后尺寸 {w}×{h} 超出目标宽高范围，请减小倍率。")
        return replace(self, high_size=f"{w}x{h}", scale=None)

    @property
    def two_pass(self):
        return bool(self.scale is not None or self.upscaler or self.high_size or self.split or self.denoise is not None
                    or self.refine_steps or self.stage2_sampler != "inherit" or self.split_sigma
                    or self.stage2_spark_warmup != -1)

    def latent_spec(self, steps):
        name = (_file_id if self.registered_upscaler else asset)(self.upscaler, "latent upscaler")
        if name.lower() in ("none", "off"):
            raise ValueError("潜空间放大需要模型，none/off 不会放大。")
        if (not isinstance(self.high_size, str) or not re.fullmatch(r"[1-9][0-9]*x[1-9][0-9]*", self.high_size)
                or any(int(x) % 32 for x in self.high_size.split("x"))):
            raise ValueError("潜放目标宽高须为 32 的正整数倍，例：1120x640。")
        if self.stage2_sampler not in SAMPLERS:
            raise ValueError("Invalid Tela stage2_sampler")
        if type(self.refine_steps) is not int or not 0 <= self.refine_steps <= 1000:
            raise ValueError("refine_steps: 0 沿用原表尾段，或指定 1–1000 步。")
        if not 0 <= _number(self.split_sigma, "split_sigma") < 1:
            raise ValueError("split_sigma: 0 沿用原表，或输入 (0, 1) 之间的值。")
        parts = [name]
        if self.denoise is not None:
            if self.split or self.split_sigma:
                raise ValueError("refine 不能同时指定 split 或 split_sigma。")
            if not 0 < _number(self.denoise, "denoise") <= 1:
                raise ValueError("denoise 必须大于 0 且不超过 1。")
            parts.append(f"denoise={self.denoise}")
            if self.refine_steps:
                parts.append(f"steps={self.refine_steps}")
        else:
            if self.refine_steps:
                raise ValueError("refine_steps 需要指定 denoise。")
            if not isinstance(self.split, str) or not re.fullmatch(r"[1-9][0-9]*\+[1-9][0-9]*", self.split):
                raise ValueError("潜放切换步数例：4+2")
            low, high = map(int, self.split.split("+"))
            if max(low, high) > 1000:
                raise ValueError("Tela split 每段步数须在 1–1000 之间。")
            n = steps or (len(self.knots.split(",")) - 1 if self.knots else None)
            if n is not None and n != low + high:
                raise ValueError("切换前后步数之和须与所填采样表或步数一致。完整采样后再细化请选 refine。")
            parts.append(self.split)
            if self.split_sigma:
                if self.knots and c_float(self.split_sigma).value >= c_float(float(self.knots.split(",")[low - 1])).value:
                    raise ValueError("split_sigma 必须小于切换前一步的 sigma。")
                parts.append(f"split={self.split_sigma}")
        if self.stage2_sampler != "inherit":
            parts.append("sampler=" + self.stage2_sampler)
        if self.stage2_spark_warmup != -1:
            if not 0 <= _number(self.stage2_spark_warmup, "stage2_spark_warmup") <= 1:
                raise ValueError("stage2_spark_warmup must be in [0,1] or -1")
            parts.append(f"spark-warmup={self.stage2_spark_warmup}")
        return ":".join([*parts, "size=" + self.high_size])

    def fields(self, steps):
        result = {}
        for key, allowed in (("sampler", SAMPLERS), ("step_cache", STEP_CACHE), ("spark", SWITCH),
                             ("spectral", [*SWITCH, "speed"]), ("ref_cache", ["inherit", "auto", "off", "dna"]),
                             ("ref_tokens", ["inherit", "full", "codec", "pcrg"])):
            value = getattr(self, key)
            if value not in allowed:
                raise ValueError(f"Invalid Tela {key}")
            if value != "inherit":
                result[key.replace("_", "-")] = value
        if self.shift:
            result["shift"] = _schedule_values(self.shift, "/", "shift")
        if self.knots:
            if steps:
                raise ValueError("自定义 knots 已确定步数，steps 请设为 0，避免覆盖采样表。")
            result["knots"] = _schedule_values(self.knots, ",", "knots")
        if not 0 <= _number(self.spark_topk, "spark_topk") <= 1:
            raise ValueError("spark_topk must be in [0,1]")
        if self.spark_topk:
            result["spark-topk"] = self.spark_topk
        if self.spark_warmup != -1:
            if not 0 <= _number(self.spark_warmup, "spark_warmup") <= 1:
                raise ValueError("spark_warmup must be in [0,1] or -1")
            result["spark-warmup"] = self.spark_warmup
        if self.two_pass:
            result["latent-upscaler"] = self.latent_spec(steps)
        return result

    def quant(self):
        out = []
        for key, values in QUANT.items():
            value = getattr(self, key)
            if value not in values:
                raise ValueError(f"Invalid Tela quant: {key}")
            if value != "inherit":
                for part in (("vae-video-enc", "vae-video-dec") if key == "vae" else (key,)):
                    out.append(f"{part}={value}")
        return out


@dataclass(frozen=True)
class Media:
    field: str
    extension: str
    data: bytes


def references(image=None, video=None, audio=None):
    items = []
    if image is not None:
        if len(image.shape) != 4 or not len(image):
            raise ValueError("参考图片需要至少一张。")
        items.extend(Media("refs", "png", tela_media.image_png(image[i:i+1])) for i in range(len(image)))
    if video is not None:
        items.append(Media("refs", "mp4", tela_media.video_mp4(video)))
    if audio is not None:
        items.append(Media("refs", "wav", tela_media.audio_wav(audio)))
    return tuple(items)


@dataclass
class Recipe:
    fields: dict
    media: list[Media]
    loras: list[str]
    quant: list[str]
    output_size: tuple[int, int]
    requested_two_pass: dict | None = None
    # Selections are resolved on the *local* backend only; never send a host path to HTTP.
    model_file: str | None = None
    upscaler_file: str | None = None
    lora_files: tuple = ()

    def http(self):
        if self.quant:
            raise ValueError("HTTP 不接受 quant。请在 tela serve 启动时配置，或选本地直跑。")
        result = dict(self.fields)
        if self.loras:
            result["options"] = ["lora=" + s for s in self.loras]
        for item in self.media:
            value = "data:" + MIME[item.extension] + ";base64," + base64.b64encode(item.data).decode("ascii")
            if item.field == "refs":
                result.setdefault("refs", []).append(value)
            else:
                result[item.field] = value
        return result

    @property
    def output_frames(self):
        # Match H3 round_up_frames without changing the submitted number.
        n = self.fields["frames"]
        return n + (5 - n) % 17

    def decode(self, blob):
        video, info = tela_media.decode_mp4(blob, expected_width=self.output_size[0],
                                           expected_height=self.output_size[1], expected_frames=self.output_frames)
        if info["has_audio"] != (self.fields["audio"] != "none"):
            raise ValueError("Tela 成片的音轨与 audio 设置不符，未替换或补入静音。")
        info["sha256"] = hashlib.sha256(blob).hexdigest()
        return video, info

    def summary(self):
        # No prompts or uploaded media in the UI receipt.
        extra = {"requested_two_pass": self.requested_two_pass} if self.requested_two_pass else {}
        return dict(**extra, requested={k: v for k, v in self.fields.items() if not k.startswith("prompt")},
                    expected_output_frames=self.output_frames, loras=self.loras, quant=self.quant,
                    inputs=[dict(kind=m.field, type=m.extension, sha256=hashlib.sha256(m.data).hexdigest())
                            for m in self.media],
                    note="这些是请求值，不证明特定 CUDA 内核命中。Tela 不继承 Comfy MODEL 上的补丁。")


def build(*, prompt, width, height, frames, seed, model="", steps=0, cfg=1.0, audio="generate",
          negative="", reference_image=None, first_frame=None, last_frame=None, refs=None, loras=None, options=None,
          unet_name=None, ref_images=None, ref_videos=None, ref_video_audios=None, ref_audios=None):
    opts = Options() if options is None else options
    for key, value in (("width", width), ("height", height), ("frames", frames), ("seed", seed), ("steps", steps)):
        if type(value) is not int or value < (0 if key in ("seed", "steps") else 1):
            raise ValueError(f"Invalid {key}")
    factor = opts.scale
    opts = opts.for_size(width, height)
    if frames == 1:
        raise ValueError("frames=1 是静帧任务。此节点输出视频，请使用 5、22、39、56、73 等帧数。")
    if not prompt.strip() or "\0" in prompt or "\0" in negative:
        raise ValueError("请输入有效的 Tela 提示词。")
    if audio not in ("generate", "forced", "none") or _number(cfg, "cfg") < 0:
        raise ValueError("Invalid audio mode or CFG")
    fields = dict(prompt=prompt, size=f"{width}x{height}", frames=frames, seed=seed, audio=audio)
    if negative:
        fields["prompt-neg"] = negative
    picked = unet_name if unet_name not in (None, "", "[manual]") else None
    if picked:
        fields["model"] = _file_id(picked, "checkpoint")
    elif model:
        fields["model"] = asset(model, "checkpoint")
    if steps:
        fields["steps"] = steps
    if cfg:
        fields["cfg"] = cfg
    fields.update(opts.fields(steps))
    selected = ["none"] if opts.reset_loras else []
    loras = tuple(loras or ())
    selected.extend(item.spec() for item in loras)
    selections = ((None,) if opts.reset_loras else ()) + tuple(
        item.name if item.registered else None for item in loras)
    media = list(references(reference_image))
    media.extend(_direct_media(ref_images, ref_videos, ref_video_audios, ref_audios))
    for item in refs or ():
        if not isinstance(item, Media) or item.field != "refs" or item.extension not in MIME:
            raise ValueError("Invalid Tela reference")
        media.append(item)
    if audio == "forced":
        waves = sum(m.extension == "wav" for m in media)
        videos = sum(m.extension == "mp4" for m in media)
        if waves > 1 or (not waves and videos != 1):
            raise ValueError("forced 请连接一条独立音频，或仅一个含音轨的参考视频。")
        if not waves:
            clip = next(m for m in media if m.extension == "mp4")
            if not tela_media.has_audio_track(clip.data):
                raise ValueError("forced 参考视频没有音轨。请连接一条音频，或改选 generate / none。")
    for field, img in (("first-frame", first_frame), ("last-frame", last_frame)):
        if img is not None:
            media.append(Media(field, "png", tela_media.image_png(img)))
    output_size = tuple(map(int, opts.high_size.split("x"))) if opts.high_size else (width, height)
    dual = None
    if opts.two_pass:
        if opts.split:
            low, high = map(int, opts.split.split("+"))
        else:
            low = steps or (len(opts.knots.split(",")) - 1 if opts.knots else None)
            high = opts.refine_steps or None  # Engine selects the tail; do not claim measured NFEs.
        dual = dict(mode="split" if opts.split else "refine", input_size=fields["size"],
                    target_size=opts.high_size, stage1_steps=low, stage2_steps=high,
                    stage2_sampler=opts.stage2_sampler, denoise=opts.denoise,
                    split_sigma=opts.split_sigma or None, upscaler=opts.upscaler)
        if factor is not None:
            dual.update(size_mode="scale", scale=factor)
    return Recipe(fields, media, selected, opts.quant(), output_size, dual,
                  picked, opts.upscaler if opts.registered_upscaler else None, selections)
