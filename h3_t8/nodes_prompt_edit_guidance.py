from comfy_api.latest import io

from .prompt_edit_guidance import PromptEditGuider
from .prompt_edit_scope import MASK_MODES, PromptEditScope


SCOPE_TYPE = io.Custom("T8_H3_PROMPT_EDIT_SCOPE")


class MiniMaxH3PromptEditGuiderT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MiniMaxH3PromptEditGuiderT8",
                         display_name="H3 Prompt Edit Guidance / 提示词定向编辑 (EXP/T8)",
                         category="T8/MiniMax H3/Sampling/Experimental", is_experimental=True,
                         description="Use original and edited prompts with the same actual media. "
                                     "0 uses original; 1 uses edited; other strengths evaluate two branches. "
                                     "Different text lengths use native position layouts.",
                         inputs=[io.Model.Input("model"), io.Conditioning.Input("original"),
                                 io.Conditioning.Input("edited"),
                                 io.Float.Input("edit_strength", default=1.1, min=-100.0, max=100.0, step=0.05),
                                 io.Int.Input("first_step", default=0, min=0, max=1000000),
                                 SCOPE_TYPE.Input("edit_scope", optional=True,
                                     tooltip="接入才启用音画独立强度和时空遮罩；接入时替代单一 edit_strength。")],
                         outputs=[io.Guider.Output("guider")])

    @classmethod
    def execute(cls, model, original, edited, edit_strength, first_step, edit_scope=None):
        return io.NodeOutput(PromptEditGuider(model, original, edited, edit_strength, first_step, edit_scope))


class MiniMaxH3PromptEditAuditT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MiniMaxH3PromptEditAuditT8",
                         display_name="H3 Prompt Edit Report / 定向编辑运行报告 (EXP/T8)",
                         category="T8/MiniMax H3/Sampling/Experimental", is_experimental=True,
                         inputs=[io.Latent.Input("av_latent"), io.Guider.Input("guider")],
                         outputs=[io.Latent.Output("av_latent"), io.String.Output("report_json")])

    @classmethod
    def execute(cls, av_latent, guider):
        if not isinstance(guider, PromptEditGuider):
            raise TypeError("Connect the T8 prompt-edit guider whose execution is being reported")
        return io.NodeOutput(av_latent, guider.report())


NODES = [MiniMaxH3PromptEditGuiderT8, MiniMaxH3PromptEditAuditT8]


class MiniMaxH3PromptEditScopeT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3PromptEditScopeT8",
            display_name="H3 Prompt Edit Scope / 提示词编辑音画范围 (EXP/T8)",
            category="T8/MiniMax H3/Sampling/Experimental", is_experimental=True,
            description="分开控制声音和画面中原提示词→编辑提示词的预测差分；不冻结画面像素或音频。",
            inputs=[
                io.Float.Input("video_strength", default=1., min=-100., max=100., step=.05, display_name="画面强度"),
                io.Float.Input("audio_strength", default=0., min=-100., max=100., step=.05, display_name="声音强度"),
                io.Float.Input("video_start", default=0., min=0., max=None, step=.01, display_name="画面起点（秒）"),
                io.Float.Input("video_end", default=0., min=0., max=None, step=.01, display_name="画面终点（秒；0=片尾）"),
                io.Float.Input("audio_start", default=0., min=0., max=None, step=.01, display_name="声音起点（秒）"),
                io.Float.Input("audio_end", default=0., min=0., max=None, step=.01, display_name="声音终点（秒；0=片尾）"),
                io.Combo.Input("mask_mode", options=list(MASK_MODES), default="static", display_name="画面遮罩模式"),
                io.Mask.Input("video_mask", optional=True, display_name="画面遮罩（白色允许编辑）"),
            ],
            outputs=[SCOPE_TYPE.Output("edit_scope")],
        )

    @classmethod
    def execute(cls, **kwargs):
        return io.NodeOutput(PromptEditScope(**kwargs))
