"""Opt-in audio tools; preserve every existing node and widget order."""
import json

from comfy_api.latest import io

from . import audio_spans as api

CATEGORY = "T8/MiniMax H3/Audio"


def _output(*values):
    report = json.dumps(values[-1], ensure_ascii=False, allow_nan=False)
    return io.NodeOutput(*values[:-1], report, ui={"text": [report]})


def _selection():
    return [io.String.Input("spans_json", default="[]", multiline=True,
                tooltip="全片秒数 [起,止)，例如 [[0,1.25],[2.5,4]]；重叠合并，[] 不保留。"),
            io.Float.Input("shot_start_seconds", default=0., min=0., step=.001,
                tooltip="本镜在全片中的起始秒数；全片原声及音乐不按镜头重置。")]


class MiniMaxH3StereoFoldT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=cls.__name__, display_name="H3 Audio · 指定布局下混 / Stereo Fold (T8)",
            category=CATEGORY, description="按原声道排列保留中置，归一化矩阵，不混 LFE。请在任何截取声道的节点之前使用。",
            inputs=[io.Audio.Input("audio"), io.Combo.Input("layout", options=["mono_or_stereo", *api.LAYOUTS],
                tooltip="5.1 对应 FL FR FC LFE BL BR；5.1(side) 最后两路是 SL SR。")],
            outputs=[io.Audio.Output("audio"), io.String.Output("report_json")])

    @classmethod
    def execute(cls, audio, layout):
        return _output(*api.stereo(audio, layout))


class MiniMaxH3AudioSpansT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=cls.__name__, display_name="H3 Audio · 多段保音 / Span Lock (T8)",
            category=CATEGORY, is_experimental=True,
            description="双时钟设置后、引导器之前。40 Hz 向上对齐；已有硬锁优先。guide_only 按指定去噪引导；"
                        "clean 锁采样区；noised 复用采样噪声。无损原声需在解码后接 Span Master。",
            inputs=[io.Model.Input("model"), io.Latent.Input("av_latent"), io.Audio.Input("source_audio"),
                    io.Vae.Input("audio_vae"), *_selection(), io.Combo.Input("mode", options=list(api.MODES)),
                    io.Float.Input("guide_denoise", default=.65, min=0., max=1., step=.01)],
            outputs=[io.Model.Output("model"), io.Latent.Output("av_latent"),
                     io.String.Output("spans_json"), io.Float.Output("shot_start_seconds"),
                     io.String.Output("report_json")])

    @classmethod
    def execute(cls, model, av_latent, source_audio, audio_vae, spans_json, shot_start_seconds, mode, guide_denoise):
        m, av, report = api.prepare(model, av_latent, source_audio, audio_vae, spans_json,
                                    shot_start_seconds, mode, guide_denoise)
        return _output(m, av, spans_json, shot_start_seconds, report)


class MiniMaxH3SpanMasterT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=cls.__name__, display_name="H3 Audio · 保原声与跨镜音乐 / Span Master (T8)",
            category=CATEGORY, description="全片原声和音乐与成片须同采样率、精度和声道。先混音乐，再逐样本回贴选段；"
                "淡变只在保留段外，音乐到指定位置停止，不循环、不自动限幅。精确直通仅指编码前 PCM。",
            inputs=[io.Audio.Input("generated"), *_selection(),
                    io.Float.Input("music_start_seconds", default=0., min=0., step=.001),
                    io.Float.Input("music_stop_seconds", default=0., min=0., step=.001, tooltip="0 为播放至原曲结尾"),
                    io.Float.Input("music_gain", default=.2, min=0., max=1., step=.01),
                    io.Float.Input("fade_ms", default=10., min=0., step=1.),
                    io.Audio.Input("source_audio", optional=True), io.Audio.Input("music", optional=True)],
            outputs=[io.Audio.Output("audio"), io.String.Output("report_json")])

    @classmethod
    def execute(cls, **kwargs):
        return _output(*api.deliver(**kwargs))


NODES = [MiniMaxH3StereoFoldT8, MiniMaxH3AudioSpansT8, MiniMaxH3SpanMasterT8]
