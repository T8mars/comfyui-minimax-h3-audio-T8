"""Opt-in four-step AnyFlow 2.0 recipe nodes; no defaults or queue entry points."""
import json
import logging

import folder_paths
from comfy_api.latest import io

from .anyflow2_contract import bind_release, evaluation_clocks, load_full_release, load_split_release

CATEGORY = "T8/MiniMax H3/Sampling/Experimental"
LOG = logging.getLogger(__name__)


def _weight(name, tooltip):
    return io.Combo.Input(name, options=folder_paths.get_filename_list("loras"), tooltip=tooltip)


def _path(name):
    return folder_paths.get_full_path_or_raise("loras", name)


def _finish(model, av_latent, release, chosen):
    prepared, sampler, sigmas, coverage = bind_release(model, av_latent, release)
    _, (_, audio), _ = evaluation_clocks()
    forward = prepared.get_model_object("diffusion_model.final_layer.forward")
    for text in release.metadata_warnings:
        LOG.warning("AnyFlow 2.0: %s", text)
    report = {
        "schema": "t8.anyflow2.release_setup.v1",
        "status": "prepared_not_sampled",
        "layout": release.mode,
        "ordered_weights": chosen,
        "registered_body": coverage,
        "nfe_expected": 4,
        "video_sigmas": sigmas.tolist(),
        "audio_sigmas": audio.tolist(),
        "video_audio_shifts": [12.0, 3.0],
        "existing_final_forward_delegated": bool(getattr(forward, "anyflow2_delegates_previous", False)),
        "metadata_warnings": list(release.metadata_warnings),
        "existing_user_patches_preserved": True,
        "model_filename_or_provenance_gate": False,
        "qualification": "Use one complete four-step schedule. Other model/LoRA combinations are not quality certified."
    }
    return io.NodeOutput(prepared, sampler, sigmas, json.dumps(report, ensure_ascii=False, indent=2))


def _outputs():
    return [io.Model.Output("model"), io.Sampler.Output("sampler"), io.Sigmas.Output("sigmas"),
            io.String.Output("report_json")]


class MiniMaxH3AnyFlow2FullSetupEXPT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=cls.__name__, display_name="H3 AnyFlow 2.0 · 完整权重四步 / Full (EXP/T8)",
            category=CATEGORY, is_experimental=True,
            description="选择作者完整 EMA .pt。接 AV latent，输出 MODEL / SAMPLER / SIGMAS；"
                        "用 BasicGuider 的正向条件和完整四步 sigma。音、画时钟分别为 3、12。"
                        "它不是普通 LoRA 加载器，也不会自动生成第二采。",
            inputs=[io.Model.Input("model"), io.Latent.Input("av_latent"),
                    _weight("full_weights", "模型目录 loras 下作者发布的完整 AnyFlow 2.0 EMA .pt。")],
            outputs=_outputs(),
        )

    @classmethod
    def execute(cls, model, av_latent, full_weights):
        return _finish(model, av_latent, load_full_release(_path(full_weights)), [full_weights])


class MiniMaxH3AnyFlow2SplitSetupEXPT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=cls.__name__, display_name="H3 AnyFlow 2.0 · 主体＋四步头 / Split (EXP/T8)",
            category=CATEGORY, is_experimental=True,
            description="主体四步通用，每一步只用该槽位的音画步头。按 1→4 连接文件，不要把四个头"
                        "串接为普通 LoRA。只按实际张量合同检查；来源或标号不一致只提示，保留选项。",
            inputs=[io.Model.Input("model"), io.Latent.Input("av_latent"),
                    _weight("body_weights", "模型目录 loras 下拆分版 body safetensors。"),
                    *[_weight(f"step_{i}_weights", f"第 {i} 个 sigma 区间实际使用的折叠音画步头。")
                      for i in range(1, 5)]],
            outputs=_outputs(),
        )

    @classmethod
    def execute(cls, model, av_latent, body_weights,
                step_1_weights, step_2_weights, step_3_weights, step_4_weights):
        ordered = [step_1_weights, step_2_weights, step_3_weights, step_4_weights]
        release = load_split_release(_path(body_weights), tuple(_path(name) for name in ordered))
        return _finish(model, av_latent, release, [body_weights, *ordered])


NODES = [MiniMaxH3AnyFlow2FullSetupEXPT8, MiniMaxH3AnyFlow2SplitSetupEXPT8]
