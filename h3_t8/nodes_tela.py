"""T8 optional Tela job nodes. All native nodes remain independent."""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace

from comfy_api.latest import io

from . import tela_local, tela_resources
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
        from comfy.model_management import throw_exception_if_processing_interrupted as interrupt
        interrupt()
        if backend == LOCAL:
            report = tela_local.inspect(interrupt=interrupt)
        elif backend == SERVICE:
            report = TelaClient(timeout=15, interrupt=interrupt).inspect()
        else:
            raise ValueError("Unknown Tela backend")
        return _result(dict(backend=backend, available=tela_resources.snapshot(), **report))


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
        session = tela_resources.Session(backend, getattr(kwargs.get("options"), "resources", None))
        ok = False
        try:
            if backend == LOCAL:
                video, report = tela_local.render(recipe, timeout=timeout_s, interrupt=interrupt,
                                                  progress=bar.update_absolute, resources=session)
            else:
                client = TelaClient(timeout=timeout_s, interrupt=interrupt, resources=session)
                video, report = client.render(recipe.http(), recipe.decode, bar.update_absolute)
                report["backend"] = SERVICE
            # Report timing anomalies without modifying or discarding the movie.
            info = report.get("result", {})
            session.decoded(info)
            alerts = info.get("timing", {}).get("warnings", [])
            if alerts:
                session.warnings.extend(alerts)
                report["warning"] = " ".join(filter(None, (report.get("warning"), *alerts,
                                                          "成片与原音保持不变，请核对。")))
            ok = True
        finally:
            session.finish(ok)
        return _result({**report, **recipe.summary(), "resources": session.report}, video)


class MiniMaxH3TelaTwoPassT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=cls.__name__, display_name="H3 Tela · 潜空间双采 / Two Pass (T8)",
            category=CATEGORY, is_experimental=True,
            description="接在「加速与采样」和「极速生成」之间。split 将同一采样表拆成两段；"
                        "refine 在一采完成后放大、加噪并细化。上游 upscaler / split / high_size 留空。"
                        "只使用当前模式的参数，不更换底模或 LoRA。",
            inputs=[_combo("mode", ["split", "refine"], display_name="双采方式 / mode",
                           tooltip="split：4+2 / 4+4。refine：完整 6 步后另加 3 步。"),
                    io.String.Input("upscaler", display_name="潜放模型 / upscaler",
                                    default="minimax_h3_latent_upscaler_3d_fp16.safetensors",
                                    tooltip="Tela 模型目录中潜空间放大器的文件名，不是底模。"),
                    io.Int.Input("target_width", display_name="目标宽度", default=1120, min=32, max=65536, step=32),
                    io.Int.Input("target_height", display_name="目标高度", default=640, min=32, max=65536, step=32),
                    _combo("stage2_sampler", SAMPLERS, display_name="二采采样器",
                           tooltip="二采采样器。inherit 沿用一采，不改变一采的采样器。"),
                    io.String.Input("split", display_name="split · 分段步数", default="4+2",
                                    tooltip="仅 split：如 4+2 或 4+4；总和须匹配上游采样表。"),
                    io.Float.Input("denoise", display_name="refine · 降噪", default=.8, min=.000001, max=1., step=.01,
                                   tooltip="仅 refine：二采起始噪声强度，越高改动越大。"),
                    io.Int.Input("refine_steps", display_name="refine · 额外步数", default=3, min=0, max=1000,
                                 tooltip="仅 refine：额外细化步数。0 从 denoise 处沿用原表尾段，正值按步数重新排表。"),
                    io.Float.Input("split_sigma", display_name="split · 切换 σ", default=0., min=0., max=.999999, step=.01, advanced=True,
                                   tooltip="仅 split：0 沿用采样表。指定非零值会重排二采 sigma。"),
                    io.Float.Input("stage2_spark_warmup", default=-1., min=-1., max=1., step=.01, advanced=True,
                                   tooltip="二采 Spark 预热；-1 沿用引擎，0–1 指定比例。不自动开启 Spark。"),
                    OPT.Input("options", optional=True)],
            outputs=[OPT.Output("options")])

    @classmethod
    def execute(cls, mode, upscaler, target_width, target_height, stage2_sampler="inherit",
                split="4+2", denoise=.8, refine_steps=3, split_sigma=0., stage2_spark_warmup=-1., options=None):
        base = Options() if options is None else options
        if base.two_pass:
            raise ValueError("双采已设置。请只接一个双采节点，并将上游 upscaler、split、high_size 留空。")
        if mode == "split":
            branch = dict(split=split, split_sigma=split_sigma)
        elif mode == "refine":
            branch = dict(denoise=denoise, refine_steps=refine_steps)
        else:
            raise ValueError("Tela 双采模式请选择 split 或 refine。")
        if type(target_width) is not int or type(target_height) is not int:
            raise ValueError("双采目标尺寸须为整数。")
        result = replace(base, upscaler=upscaler, high_size=f"{target_width}x{target_height}",
                         stage2_sampler=stage2_sampler, stage2_spark_warmup=stage2_spark_warmup, **branch)
        result.fields(0)  # Validate knots before indexing; Video checks actual step count.
        return io.NodeOutput(result)


class MiniMaxH3TelaResourcesT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=cls.__name__, display_name="H3 Tela · 资源与速度 / Resources (T8)",
            category=CATEGORY, is_experimental=True,
            description="接到极速生成的 options，可与加速和双采串联。auto 显存够用不卸载。"
                        "预算单位 MiB，服务端预算只能在启动时调整；不会修改采样参数。",
            inputs=[_combo("policy", ["auto", "fixed", "release", "off"], display_name="显存策略",
                           tooltip="auto 按需回收和收紧预算；fixed 按需回收但固定预算；release 先卸载同卡 Comfy 模型；off 不回收、不自动调预算。"),
                    io.Int.Input("vram_mb", display_name="直跑显存预算 · MiB", default=0, min=0, max=2147483647,
                                 tooltip="0 沿用 T8_TELA_VRAM_MB 或引擎设置。常驻服务需在启动时设置。"),
                    io.Int.Input("ram_mb", display_name="直跑内存预算 · MiB", default=0, min=0, max=2147483647,
                                 tooltip="0 沿用 T8_TELA_RAM_MB 或引擎设置。预算不是进程硬上限。"),
                    io.Int.Input("reserve_mb", display_name="显存预留 · MiB", default=1536, min=0, max=2147483647,
                                 tooltip="给桌面和其他任务留出的空间。根据驱动可用量判断，不重复计入缓存。"),
                    _combo("service_after", ["inherit", "immediate", "delayed"], display_name="常驻服务 · 完成后",
                           tooltip="inherit 遵循服务策略；immediate 立即、delayed 空闲后请求卸载。后两项仅用于自己的独占服务。"),
                    io.Int.Input("idle_seconds", display_name="延迟卸载 · 秒", default=90, min=1,
                                 max=tela_resources.MAX_IDLE,
                                 tooltip="仅 delayed。连续任务会取消旧计时，服务自身的超时仍然有效。"),
                    io.Boolean.Input("monitor", display_name="实时状态", default=True,
                                     tooltip="约每秒显示整卡占用、系统可用内存和引擎阶段。"),
                    OPT.Input("options", optional=True)],
            outputs=[OPT.Output("options")])

    @classmethod
    def execute(cls, options=None, **kwargs):
        base = Options() if options is None else options
        if base.resources is not None:
            raise ValueError("资源策略已设置。请只连接一个 Tela 资源与速度节点。")
        return io.NodeOutput(replace(base, resources=tela_resources.Policy(**kwargs)))


NODES = [MiniMaxH3TelaCheckT8, MiniMaxH3TelaRefsT8, MiniMaxH3TelaLoRAT8,
         MiniMaxH3TelaOptionsT8, MiniMaxH3TelaVideoT8, MiniMaxH3TelaTwoPassT8, MiniMaxH3TelaResourcesT8]
