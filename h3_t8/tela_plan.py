"""One explicit H3 recipe for both Tela transports. Never serialize a Comfy MODEL."""
from __future__ import annotations

import base64
import hashlib
import math
import re
from dataclasses import dataclass

from . import tela_media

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


@dataclass(frozen=True)
class Lora:
    name: str
    strength: float
    placement: str

    def spec(self):
        name = asset(self.name, "LoRA")
        if name.lower() in ("none", "off") or self.placement not in ("fold", "branch", "ref"):
            raise ValueError("Invalid LoRA or placement; use the explicit reset option to clear LoRAs")
        return f"{name}:{_number(self.strength, 'strength')}:{self.placement}"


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
            if not re.fullmatch(r"\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?", self.shift):
                raise ValueError("shift 例：12/3")
            result["shift"] = self.shift
        if self.knots:
            if steps:
                raise ValueError("自定义 knots 已确定步数，steps 请设为 0，避免覆盖采样表。")
            parts = self.knots.split(",")
            if len(parts) < 2 or not all(re.fullmatch(r"(?:\d+(?:\.\d*)?|\.\d+)", v.strip()) for v in parts):
                raise ValueError("knots 应为逗号分隔的数字。")
            result["knots"] = ",".join(v.strip() for v in parts)
        if not 0 <= _number(self.spark_topk, "spark_topk") <= 1:
            raise ValueError("spark_topk must be in [0,1]")
        if self.spark_topk:
            result["spark-topk"] = self.spark_topk
        if self.spark_warmup != -1:
            if not 0 <= _number(self.spark_warmup, "spark_warmup") <= 1:
                raise ValueError("spark_warmup must be in [0,1] or -1")
            result["spark-warmup"] = self.spark_warmup
        if self.split or self.upscaler or self.high_size:
            name = asset(self.upscaler, "latent upscaler")
            if not re.fullmatch(r"[1-9]\d*\+[1-9]\d*", self.split):
                raise ValueError("潜放切换步数例：4+2")
            if not re.fullmatch(r"[1-9]\d*x[1-9]\d*", self.high_size):
                raise ValueError("潜放目标宽高例：1120x640")
            n = steps or (len(self.knots.split(","))-1 if self.knots else None)
            if n and n != sum(map(int, self.split.split("+"))):
                raise ValueError("切换前后步数之和须与所填采样表或步数一致。")
            result["latent-upscaler"] = f"{name}:{self.split}:size={self.high_size}"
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
        return dict(requested={k: v for k, v in self.fields.items() if not k.startswith("prompt")},
                    expected_output_frames=self.output_frames, loras=self.loras, quant=self.quant,
                    inputs=[dict(kind=m.field, type=m.extension, sha256=hashlib.sha256(m.data).hexdigest())
                            for m in self.media],
                    note="这些是请求值，不证明特定 CUDA 内核命中。Tela 不继承 Comfy MODEL 上的补丁。")


def build(*, prompt, width, height, frames, seed, model="", steps=0, cfg=1.0, audio="generate",
          negative="", reference_image=None, first_frame=None, last_frame=None, refs=None, loras=None, options=None):
    opts = Options() if options is None else options
    for key, value in (("width", width), ("height", height), ("frames", frames), ("seed", seed), ("steps", steps)):
        if type(value) is not int or value < (0 if key in ("seed", "steps") else 1):
            raise ValueError(f"Invalid {key}")
    if frames == 1:
        raise ValueError("frames=1 是静帧任务。此节点输出视频，请使用 5、22、39、56、73 等帧数。")
    if not prompt.strip() or "\0" in prompt or "\0" in negative:
        raise ValueError("请输入有效的 Tela 提示词。")
    if audio not in ("generate", "forced", "none") or _number(cfg, "cfg") < 0:
        raise ValueError("Invalid audio mode or CFG")
    fields = dict(prompt=prompt, size=f"{width}x{height}", frames=frames, seed=seed, audio=audio)
    if negative:
        fields["prompt-neg"] = negative
    if model:
        fields["model"] = asset(model, "checkpoint")
    if steps:
        fields["steps"] = steps
    if cfg:
        fields["cfg"] = cfg
    fields.update(opts.fields(steps))
    selected = ["none"] if opts.reset_loras else []
    selected.extend(item.spec() for item in loras or ())
    media = list(references(reference_image))
    for item in refs or ():
        if not isinstance(item, Media) or item.field != "refs" or item.extension not in MIME:
            raise ValueError("Invalid Tela reference")
        media.append(item)
    if audio == "forced":
        waves = sum(m.extension == "wav" for m in media)
        videos = sum(m.extension == "mp4" for m in media)
        if waves > 1 or (not waves and videos != 1):
            raise ValueError("forced 请连接一条独立音频，或仅一个含音轨的参考视频。")
    for field, img in (("first-frame", first_frame), ("last-frame", last_frame)):
        if img is not None:
            media.append(Media(field, "png", tela_media.image_png(img)))
    output_size = tuple(map(int, opts.high_size.split("x"))) if opts.high_size else (width, height)
    return Recipe(fields, media, selected, opts.quant(), output_size)
