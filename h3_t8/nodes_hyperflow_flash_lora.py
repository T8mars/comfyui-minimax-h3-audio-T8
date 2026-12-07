import folder_paths
from comfy_api.latest import io

from .h3_lora_compat_advanced import FILE_ALPHA_POLICIES
from .hyperflow_flash_lora import load_creative_lora


class MiniMaxH3FlashCreativeLoRAT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=cls.__name__,
            display_name="H3 Flash · 创作 LoRA / Creative LoRA (T8)",
            category="T8/MiniMax H3/HyperFlow/Experimental",
            is_experimental=True,
            description=("普通创作 LoRA，不是 Flash 加速权重。使用原始层表路由，报告落层和被剪层；"
                         "强度 0 原样旁路。可串联，双采由同一底模分两套 LoRA 链。"),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input("lora_name", options=["disabled", *(
                    n for n in folder_paths.get_filename_list("loras") if n != "disabled")]),
                io.Float.Input("strength_model", default=1., step=.01),
                io.Combo.Input("block_mode", options=["auto", "original_blocks", "as_loaded", "disabled"],
                               default="auto", optional=True, advanced=True),
                io.String.Input("removed_source_blocks", default="", optional=True, advanced=True,
                                tooltip="自动读 Flash 加载器层表。只在已经核实删层时填写源层编号，如 6,21,22。"),
                io.Combo.Input("file_alpha_policy", options=list(FILE_ALPHA_POLICIES),
                               default="legacy_tensor_only", optional=True, advanced=True),
            ],
            outputs=[io.Model.Output("model"), io.String.Output("report_json")])

    @classmethod
    def execute(cls, model, lora_name, strength_model=1., block_mode="auto", removed_source_blocks="",
                file_alpha_policy="legacy_tensor_only"):
        mode = "disabled" if lora_name == "disabled" else block_mode
        path = lora_name if mode == "disabled" or strength_model == 0 else folder_paths.get_full_path_or_raise("loras", lora_name)
        result, report = load_creative_lora(model, path, strength_model, block_mode=mode, removed=removed_source_blocks,
                                            file_alpha_policy=file_alpha_policy)
        return io.NodeOutput(result, report, ui={"t8_flash_lora": [{"file": lora_name, "report_json": report}]})


NODES = [MiniMaxH3FlashCreativeLoRAT8]
