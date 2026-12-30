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


_MANUAL = "[manual]"


def _picker(key, directory, label):
    import folder_paths
    try:
        names = folder_paths.get_filename_list(directory)
    except KeyError:  # Older ComfyUI may not register latent_upscale_models.
        if directory != "latent_upscale_models":
            raise
        names = []
    return io.Combo.Input(key, options=[_MANUAL, *names],
                          optional=True, default=_MANUAL, display_name=label,
                          tooltip="与官方加载器共用 ComfyUI 目录。选择后优先；[manual] 使用原手填值。")


class MiniMaxH3TelaLoRAT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=cls.__name__, display_name="H3 Tela · 叠加 LoRA / Stack (T8)",
            category=CATEGORY, is_experimental=True,
            description="从 ComfyUI 的 LoRA 目录选模型，接到极速生成的 loras。常驻服务须能读取同名文件。",
            # Keep the first three widget positions intact for saved workflows.
            inputs=[io.String.Input("filename", optional=True, default="", advanced=True,
                                    display_name="手填文件名（仅 manual / 旧图）",
                                    tooltip="选 [manual] 时使用。远端服务可填服务端文件名，不传本地路径。"),
                    io.Float.Input("strength", optional=True, default=1.0, min=-1000., max=1000., step=.01,
                                   display_name="模型强度 / strength"),
                    io.Combo.Input("placement", options=["fold", "branch", "ref"], optional=True,
                                   default="fold", display_name="加载方式 / placement"),
                    LORAS.Input("previous", optional=True),
                    _picker("lora_name", "loras", "选择 LoRA / lora_name")],
            outputs=[LORAS.Output("loras")])

    @classmethod
    def execute(cls, filename="", strength=1., placement="fold", previous=None, lora_name=_MANUAL):
        picked = lora_name not in (_MANUAL, "", None)
        if not picked and not filename:
            raise ValueError("请从 lora_name 选择 LoRA，或切到 [manual] 后在高级选项填写文件名。")
        item = Lora(lora_name if picked else filename, strength, placement, registered=picked)
        item.spec()
        return io.NodeOutput((*tuple(previous or ()), item))


class MiniMaxH3TelaOptionsT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=cls.__name__, display_name="H3 Tela · 加速与采样 / Options (T8)",
            category=CATEGORY, is_experimental=True,
            description="inherit 不覆盖引擎设置。量化选项只支持本地直跑，HTTP 由服务端启动设置。"
                        "模型与 GPU 是否实际走了指定内核，请核对引擎日志。",
            inputs=[_combo("sampler", SAMPLERS), io.String.Input("shift", default="", display_name="shift（空白沿用引擎）",
                        tooltip="视频/音频，例如 12/3。EverWorld Turbo 指定 knots 时保留空白。"),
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


# Keep dynamic socket names consistent with the other T8 reference nodes.
_MEDIA_PORTS = ("ref_images", "ref_videos", "ref_video_audios", "ref_audios")
def _media_input(name, port, tip):
    if isinstance(port, list):
        field = io.MultiType.Input(name, types=port, lazy=True, tooltip=tip)
    else:
        field = port.Input(name, lazy=True, tooltip=tip)
    return io.Autogrow.Input(name + "s", optional=True, template=io.Autogrow.TemplatePrefix(
        input=field, prefix=name + "_", min=0, max=9))


def _pending_media(connected, values):
    # Core exposes nested groups here, but requests lazy evaluation by flat socket id.
    for group in _MEDIA_PORTS:
        items = values.get(group)
        items = items if isinstance(items, Mapping) else {}
        for key in connected:
            if not key.startswith(group + "."):
                continue
            value = items.get(key.split(".", 1)[1], values.get(key))
            if isinstance(value, tuple) and len(value) == 2 and value[1] == key:
                value = value[0]
            if value is None:
                yield key


class MiniMaxH3TelaVideoT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=cls.__name__, display_name="H3 Tela · 极速生成 / Video (T8)",
            category=CATEGORY, is_experimental=True,
            description="本地直跑需设置 T8_TELA_EXE，服务模式连接本机 T8_TELA_PORT（默认 8765）。"
                        "可直连图片、视频和音频，接线自动展开。native 只透传已连接的原生成片。不继承 MODEL 补丁，不自动切换路线。输出接 Save Video。",
            inputs=[_combo("backend", [LOCAL, SERVICE, NATIVE]),
                    io.String.Input("prompt", multiline=True, default=""),
                    io.String.Input("model", optional=True, default="", advanced=True, display_name="底模文件名（仅 manual / 旧图）",
                                    tooltip="选 [manual] 时手填；服务留空继承服务底模。选择 unet_name 时此项不生效。"),
                    io.Int.Input("width", optional=True, default=896, min=1, max=65536, step=32),
                    io.Int.Input("height", optional=True, default=512, min=1, max=65536, step=32),
                    io.Int.Input("frames", optional=True, default=73, min=5, max=2147483647, step=17,
                                 tooltip="H3 视频帧数为 5+17n，其他值由引擎向上对齐。"),
                    io.Int.Input("seed", optional=True, default=2608270801, min=0, max=2**53-1, control_after_generate=True,
                                 tooltip="0 可能由引擎随机选择；固定对照请用相同的非零种子。"),
                    io.Int.Input("steps", optional=True, default=0, min=0, max=2147483647, display_name="步数（0=按采样表或引擎）",
                                 tooltip="0 表示自动。有 knots 时实际步数=采样点数−1，如 7 个点为 6 步；否则沿用引擎。"),
                    io.Float.Input("cfg", optional=True, default=1.0, min=0., max=1000., step=.1, tooltip="0 继承"),
                    _combo("audio", ["generate", "forced", "none"], optional=True),
                    io.String.Input("negative", optional=True, default="", multiline=True, advanced=True),
                    io.Int.Input("timeout_s", optional=True, default=3600, min=1, max=2147483647, advanced=True),
                    io.Image.Input("reference_image", lazy=True, optional=True,
                                   display_name="参考图 / reference_image", tooltip="可选。先排此图，再排下方直接连接的参考图，最后追加 refs。"),
                    io.Image.Input("first_frame", lazy=True, optional=True),
                    io.Image.Input("last_frame", lazy=True, optional=True),
                    REF.Input("refs", lazy=True, optional=True, display_name="追加参考 / refs",
                              tooltip="兼容多媒体参考链；已有直连素材不必再接一次。"),
                    LORAS.Input("loras", lazy=True, optional=True),
                    OPT.Input("options", lazy=True, optional=True),
                    io.Video.Input("native_video", lazy=True, optional=True,
                                   display_name="原生成片直通（仅 native）",
                                   tooltip="接其他工作流的 VIDEO 成片，不是参考视频。选 native 时才读取。"),
                    _media_input("ref_image", io.Image, "追加参考图，连接后自动展开。按输入顺序对应 <Picture 1> 等。"),
                    _media_input("ref_video", [io.Video, io.Image], "参考视频：VIDEO 保留原声，IMAGE 帧批次按 24 fps。对应 <Video 1> 等。"),
                    _media_input("ref_video_audio", io.Audio, "可选，给同编号参考视频配原声。已有音轨的 VIDEO 不必重复接。"),
                    _media_input("ref_audio", io.Audio, "独立参考音频。不是给参考视频配对的原声。"),
                    _picker("unet_name", "diffusion_models", "选择底模 / unet_name")],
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
        pending = [k for k in names if kwargs.get(k) is None]
        if backend != NATIVE:
            pending.extend(_pending_media(connected, kwargs))
        return pending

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
        # Optional widgets follow the legacy model slot in Comfy serialization order.
        # API workflows may supply only unet_name, without an empty manual model string.
        recipe = build(**{"width": 896, "height": 512, "frames": 73, "seed": 2608270801, **kwargs})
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
                    io.String.Input("upscaler", optional=True, display_name="潜放文件名（仅 manual / 旧图）", advanced=True,
                                    default="minimax_h3_latent_upscaler_3d_fp16.safetensors",
                                    tooltip="Tela 模型目录中潜空间放大器的文件名，不是底模。"),
                    io.Int.Input("target_width", optional=True, display_name="目标宽度", default=1120, min=32, max=65536, step=32),
                    io.Int.Input("target_height", optional=True, display_name="目标高度", default=640, min=32, max=65536, step=32),
                    _combo("stage2_sampler", SAMPLERS, optional=True, display_name="二采采样器",
                           tooltip="二采采样器。inherit 沿用一采，不改变一采的采样器。"),
                    io.String.Input("split", optional=True, display_name="split · 分段步数", default="4+2",
                                    tooltip="仅 split：如 4+2 或 4+4；总和须匹配上游采样表。"),
                    io.Float.Input("denoise", optional=True, display_name="refine · 降噪", default=.8, min=.000001, max=1., step=.01,
                                   tooltip="仅 refine：二采起始噪声强度，越高改动越大。"),
                    io.Int.Input("refine_steps", optional=True, display_name="refine · 额外步数", default=3, min=0, max=1000,
                                 tooltip="仅 refine：额外细化步数。0 从 denoise 处沿用原表尾段，正值按步数重新排表。"),
                    io.Float.Input("split_sigma", optional=True, display_name="split · 切换 σ", default=0., min=0., max=.999999, step=.01, advanced=True,
                                   tooltip="仅 split：0 沿用采样表。指定非零值会重排二采 sigma。"),
                    io.Float.Input("stage2_spark_warmup", optional=True, default=-1., min=-1., max=1., step=.01, advanced=True,
                                   tooltip="二采 Spark 预热；-1 沿用引擎，0–1 指定比例。不自动开启 Spark。"),
                    OPT.Input("options", optional=True),
                    io.Combo.Input("size_mode", options=["fixed", "scale"], optional=True, default="fixed",
                                   display_name="目标尺寸 / fixed 固定 · scale 倍率",
                                   tooltip="旧图默认固定宽高，scale 按极速生成的实际输入尺寸计算。"),
                    io.Float.Input("scale", optional=True, default=1.3, min=0.01, max=2048., step=0.05,
                                   display_name="放大倍率 / scale",
                                   tooltip="只在 scale 生效。宽高分别取最近的 32 倍数；恰好一半时向上。"),
                    _picker("model_name", "latent_upscale_models", "选择潜放模型 / model_name")],
            outputs=[OPT.Output("options")])

    @classmethod
    def execute(cls, mode, upscaler="", target_width=1120, target_height=640, stage2_sampler="inherit",
                split="4+2", denoise=.8, refine_steps=3, split_sigma=0., stage2_spark_warmup=-1., options=None,
                size_mode="fixed", scale=1.3, model_name=_MANUAL):
        base = Options() if options is None else options
        if base.two_pass:
            raise ValueError("双采已设置。请只接一个双采节点，并将上游 upscaler、split、high_size 留空。")
        if mode == "split":
            branch = dict(split=split, split_sigma=split_sigma)
        elif mode == "refine":
            branch = dict(denoise=denoise, refine_steps=refine_steps)
        else:
            raise ValueError("Tela 双采模式请选择 split 或 refine。")
        if size_mode not in ("fixed", "scale"):
            raise ValueError("目标尺寸模式应为 fixed 或 scale。")
        if size_mode == "fixed" and (type(target_width) is not int or type(target_height) is not int):
            raise ValueError("双采目标尺寸须为整数。")
        picked = model_name not in ("", None, _MANUAL)
        result = replace(base, upscaler=model_name if picked else upscaler, registered_upscaler=picked,
                         high_size=f"{target_width}x{target_height}" if size_mode == "fixed" else "",
                         scale=scale if size_mode == "scale" else None,
                         stage2_sampler=stage2_sampler, stage2_spark_warmup=stage2_spark_warmup, **branch)
        # No input dimensions here: validate the schedule, then resolve per consuming video.
        result.for_size(32, 32).fields(0)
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
