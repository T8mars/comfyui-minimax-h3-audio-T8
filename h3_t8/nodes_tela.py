"""T8 optional Tela job nodes. All native nodes remain independent."""
from __future__ import annotations

import json
from collections.abc import Mapping

from comfy_api.latest import io

from . import tela_local
from .tela_client import TelaClient
from .tela_plan import (QUANT, SAMPLERS, STEP_CACHE, SWITCH, Lora, Options,
                        build, references)

CATEGORY = "T8/MiniMax H3/Tela"
LOCAL, SERVICE, NATIVE = "tela_local", "tela_service", "native"
OPT = io.Custom("T8_TELA_OPTIONS")
REF = io.Custom("T8_TELA_REFERENCES")
LORAS = io.Custom("T8_TELA_LORAS")


def _result(report, *items):
    text = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    return io.NodeOutput(*items, text, ui={"text": [text]})


def _combo(name, options, **kwargs):
    return io.Combo.Input(name, options=options, default=options[0], **kwargs)


class MiniMaxH3TelaCheckT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=cls.__name__, display_name="H3 Tela · 环境检查 / Check (T8)",
            category=CATEGORY, is_output_node=True, is_experimental=True,
            description="仅检查本地 CLI 版本及目录，或查询服务状态及模型 ID。不启动服务或提交渲染。",
            inputs=[_combo("backend", [LOCAL, SERVICE])], outputs=[io.String.Output("report_json")])

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")

    @classmethod
    def execute(cls, backend):
        if backend == LOCAL:
            report = tela_local.inspect()
        elif backend == SERVICE:
            report = TelaClient(timeout=15).inspect()
        else:
            raise ValueError("Unknown Tela backend")
        return _result(dict(backend=backend, **report))


class MiniMaxH3TelaRefsT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=cls.__name__, display_name="H3 Tela · 多媒体参考 / References (T8)",
            category=CATEGORY, is_experimental=True,
            description="按前一组 → 图片批次 → 视频 → 音频追加。只传媒体数据，不传 Comfy 文件名。",
            inputs=[REF.Input("previous", optional=True), io.Image.Input("image", optional=True),
                    io.Video.Input("video", optional=True), io.Audio.Input("audio", optional=True)],
            outputs=[REF.Output("refs")])

    @classmethod
    def execute(cls, previous=None, image=None, video=None, audio=None):
        items = tuple(previous or ()) + references(image, video, audio)
        if not items:
            raise ValueError("请连接参考图片、视频或音频。")
        return io.NodeOutput(items)


class MiniMaxH3TelaLoRAT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=cls.__name__, display_name="H3 Tela · 叠加 LoRA / Stack (T8)",
            category=CATEGORY, is_experimental=True,
            description="按连接顺序请求模型目录内的 LoRA。不自动清空服务预设；实际加载及合并由 Tela 处理。",
            inputs=[io.String.Input("filename", default="", tooltip="例如 pika_h3_flex_ref2va_v1_bf16.safetensors"),
                    io.Float.Input("strength", default=1.0, min=-1000., max=1000., step=.01),
                    _combo("placement", ["fold", "branch", "ref"]), LORAS.Input("previous", optional=True)],
            outputs=[LORAS.Output("loras")])

    @classmethod
    def execute(cls, filename, strength, placement, previous=None):
        item = Lora(filename, strength, placement)
        item.spec()
        return io.NodeOutput((*tuple(previous or ()), item))


class MiniMaxH3TelaOptionsT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=cls.__name__, display_name="H3 Tela · 加速与采样 / Options (T8)",
            category=CATEGORY, is_experimental=True,
            description="inherit 不覆盖引擎设置。量化选项只支持本地直跑，HTTP 由服务端启动设置。"
                        "模型与 GPU 是否实际走了指定内核，请核对引擎日志。",
            inputs=[_combo("sampler", SAMPLERS), io.String.Input("shift", default="", tooltip="视频/音频，例如 12/3"),
                    io.String.Input("knots", default="", tooltip="自定义采样表请将主节点 steps 设为 0。"),
                    _combo("spark", SWITCH), _combo("step_cache", STEP_CACHE),
                    _combo("spectral", [*SWITCH, "speed"]), _combo("ref_cache", ["inherit", "auto", "off", "dna"]),
                    _combo("ref_tokens", ["inherit", "full", "codec", "pcrg"]),
                    io.Float.Input("spark_topk", default=0., min=0., max=.95, step=.01, advanced=True,
                                   tooltip="0 沿用服务或引擎设置"),
                    io.Float.Input("spark_warmup", default=-1., min=-1., max=1., step=.01, advanced=True,
                                   tooltip="-1 沿用服务或引擎设置"),
                    io.String.Input("upscaler", default="", advanced=True, tooltip="潜空间放大模型文件名"),
                    io.String.Input("split", default="", advanced=True, tooltip="同一轨迹内切换，如 4+2"),
                    io.String.Input("high_size", default="", advanced=True, tooltip="例如 1120x640"),
                    io.Boolean.Input("reset_loras", default=False, advanced=True,
                                     tooltip="本次请求先显式清空引擎预设 LoRA，之后再按接线添加。"),
                    *[_combo(name, values, advanced=True) for name, values in QUANT.items()]],
            outputs=[OPT.Output("options")])

    @classmethod
    def execute(cls, **kwargs):
        return io.NodeOutput(Options(**kwargs))


class MiniMaxH3TelaVideoT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=cls.__name__, display_name="H3 Tela · 极速生成 / Video (T8)",
            category=CATEGORY, is_experimental=True,
            description="本地直跑需设置 T8_TELA_EXE，服务模式连接本机 T8_TELA_PORT（默认 8765）。"
                        "native 只透传已连接的原生成片。不继承 MODEL 补丁，不自动切换路线。输出接 Save Video。",
            inputs=[_combo("backend", [LOCAL, SERVICE, NATIVE]),
                    io.String.Input("prompt", multiline=True, default=""),
                    io.String.Input("model", default="", tooltip="本地需要底模文件名；服务留空继承已加载的底模。"),
                    io.Int.Input("width", default=896, min=1, max=65536, step=32),
                    io.Int.Input("height", default=512, min=1, max=65536, step=32),
                    io.Int.Input("frames", default=73, min=5, max=2147483647, step=17,
                                 tooltip="H3 视频帧数为 5+17n，其他值由引擎向上对齐。"),
                    io.Int.Input("seed", default=2608270801, min=0, max=2**53-1, control_after_generate=True,
                                 tooltip="0 可能由引擎随机选择；固定对照请用相同的非零种子。"),
                    io.Int.Input("steps", default=0, min=0, max=2147483647, tooltip="0 继承或使用 knots"),
                    io.Float.Input("cfg", default=1.0, min=0., max=1000., step=.1, tooltip="0 继承"),
                    _combo("audio", ["generate", "forced", "none"]),
                    io.String.Input("negative", default="", multiline=True, advanced=True),
                    io.Int.Input("timeout_s", default=3600, min=1, max=2147483647, advanced=True),
                    io.Image.Input("reference_image", lazy=True, optional=True),
                    io.Image.Input("first_frame", lazy=True, optional=True),
                    io.Image.Input("last_frame", lazy=True, optional=True),
                    REF.Input("refs", lazy=True, optional=True), LORAS.Input("loras", lazy=True, optional=True),
                    OPT.Input("options", lazy=True, optional=True),
                    io.Video.Input("native_video", lazy=True, optional=True, tooltip="仅 native 选中时取值。")],
            hidden=[io.Hidden.prompt, io.Hidden.unique_id, io.Hidden.dynprompt],
            outputs=[io.Video.Output("video"), io.String.Output("report_json")])

    @classmethod
    def check_lazy_status(cls, backend, **kwargs):
        names = (("native_video",) if backend == NATIVE else
                 ("reference_image", "first_frame", "last_frame", "refs", "loras", "options"))
        graph = getattr(cls.hidden, "prompt", None)
        uid = getattr(cls.hidden, "unique_id", None)
        dynamic = getattr(cls.hidden, "dynprompt", None)
        key = str(uid)
        if uid is not None and dynamic is not None and dynamic.has_node(key):
            # Loop expansion may create nodes that are absent from the original prompt.
            connected = dynamic.get_node(key)["inputs"]
        elif uid is not None and isinstance(graph, Mapping) and key in graph:
            connected = graph[key]["inputs"]
        else:
            connected = kwargs
        names = [k for k in names if k in connected]
        return [k for k in names if kwargs.get(k) is None]

    @classmethod
    def fingerprint_inputs(cls, backend, **kwargs):
        # A warm server's configuration or a local weight may change behind the same name.
        return "native" if backend == NATIVE else float("nan")

    @classmethod
    def execute(cls, backend, timeout_s=3600, native_video=None, **kwargs):
        if backend == NATIVE:
            if native_video is None:
                raise ValueError("native 模式需要连接原工作流的 VIDEO 输出。")
            return _result({"backend": NATIVE, "tela_requested": False}, native_video)
        if backend not in (SERVICE, LOCAL):
            raise ValueError("Unknown Tela backend")
        from comfy.model_management import throw_exception_if_processing_interrupted as interrupt
        from comfy.utils import ProgressBar

        interrupt()
        recipe = build(**kwargs)
        bar = ProgressBar(100)
        if backend == LOCAL:
            video, report = tela_local.render(recipe, timeout=timeout_s, interrupt=interrupt,
                                              progress=bar.update_absolute)
        else:
            client = TelaClient(timeout=timeout_s, interrupt=interrupt)
            video, report = client.render(recipe.http(), recipe.decode, bar.update_absolute)
            report["backend"] = SERVICE
        return _result({**report, **recipe.summary()}, video)


NODES = [MiniMaxH3TelaCheckT8, MiniMaxH3TelaRefsT8, MiniMaxH3TelaLoRAT8,
         MiniMaxH3TelaOptionsT8, MiniMaxH3TelaVideoT8]
