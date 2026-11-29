from comfy_api.latest import io
from .qnorm_motion import PROFILES, apply_motion


class MiniMaxH3MotionQNormT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=cls.__name__,
            display_name="H3 动作增强 / Motion Q-Norm (T8 EXP)",
            category="T8/MiniMax H3/Motion",
            description="接在当前模型的 AdaLN 与 LoRA 之后、采样器之前。0=旁路，1=完整参考倍率；不改底模文件。双采可两路独立接。更强不等于更稳。",
            inputs=[
                io.Model.Input("model"),
                io.Float.Input("strength", default=0.5, min=0.0, max=None, step=0.05),
                io.Combo.Input("profile", options=list(PROFILES), advanced=True),
                io.String.Input(
                    "block_map",
                    default="",
                    advanced=True,
                    tooltip="留空自动；手动示例：27-46:30-49（实际层:原始层）",
                ),
                io.Boolean.Input(
                    "allow_stack",
                    default=False,
                    advanced=True,
                    tooltip="允许同一分支或已烘焙参考权重叠乘",
                ),
            ],
            outputs=[io.Model.Output("model"), io.String.Output("report_json")],
        )

    @classmethod
    def execute(
        cls,
        model,
        strength=0.5,
        profile="source_curve",
        block_map="",
        allow_stack=False,
    ):
        return io.NodeOutput(
            *apply_motion(model, strength, profile, block_map, allow_stack)
        )


NODES = [MiniMaxH3MotionQNormT8]
