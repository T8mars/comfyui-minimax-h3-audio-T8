"""Wire the existing immutable Stage store into compiled Director graphs."""

MODES = ("disabled", "reuse_completed", "refresh")


def apply_stage_reuse(graph, mode="disabled"):
    if mode not in MODES:
        raise ValueError("无效的阶段复用模式")
    rows = []
    if mode != "disabled":
        for node_id, node in graph.items():
            kind = node["class_type"]
            if kind not in {"SamplerCustomAdvanced", "MiniMaxH3StageSamplerEXPT8"}:
                continue
            node["class_type"] = "MiniMaxH3StageReuseEXPT8"
            node["inputs"]["mode"] = mode
            if "stage_context" not in node["inputs"]:
                node["inputs"]["stage_role"] = "native_low" if str(node_id) == "9" else "native_high"
            rows.append(str(node_id))
    return {"mode": mode, "sampler_nodes": rows,
            "warning": ("本配方使用专用阶段接口，保持原来的保存／恢复方式；本次未启用自动阶段复用。"
                        if mode != "disabled" and not rows else None),
            "boundary": "编译接入不代表命中；实际输入与已完成文件核验后才复用。未适配的执行栈正常采样。"}


def reuse_reports(outputs):
    if not isinstance(outputs, dict):
        return []
    return [{**report, "node_id": str(node_id)}
            for node_id, value in outputs.items() if isinstance(value, dict)
            for report in (value.get("t8_stage_reuse") or []) if isinstance(report, dict)]


PREVIEW_SUFFIX = "_low_preview"


def is_low_preview(recipe):
    return isinstance(recipe, str) and recipe.endswith(PREVIEW_SUFFIX)


def preview_stage(outputs):
    """Only a complete native LOW receipt is eligible, never the displayed MP4."""
    reports = [r for r in reuse_reports(outputs) if r["node_id"] == "9"]
    if len(reports) != 1:
        return None
    row = reports[0]
    path, digest = row.get("artifact_path"), row.get("artifact_sha256")
    if (row.get("status") not in {"refreshed", "miss_saved", "verified_hit"}
            or not isinstance(path, str) or not path
            or not isinstance(digest, str) or len(digest) != 64):
        return None
    return {"artifact_path": path, "artifact_sha256": digest}


def apply_take_operation(built, operation, parent=None):
    if operation not in {"low_preview", "promote_preview"}:
        raise ValueError("未知试镜操作")
    sampling, graph = built["sampling"], built["prompt"]
    low = graph.get("9")
    if (sampling.get("mode") != "two_pass" or not sampling.get("low_preview") or not low
            or low["class_type"] not in {"SamplerCustomAdvanced", "MiniMaxH3StageReuseEXPT8"}):
        raise ValueError("请选择导演台的标准双采后试镜；没有改用其他采样配方。")
    low["class_type"] = "MiniMaxH3StageReuseEXPT8"
    low["inputs"].update(stage_role="native_low")
    if operation == "low_preview":
        low["inputs"]["mode"] = "refresh"
        preview = sampling["low_preview"]
        graph["10"]["inputs"]["av_latent"] = preview["denoised"]
        if preview["audio"] is not None:
            graph["11"]["inputs"]["audio"] = preview["audio"]
        save = graph["12"]["inputs"]
        save["filename_prefix"] = save["filename_prefix"].replace("T8_Director/", "T8_DirectorPreviews/", 1)
        built["recipe"] += PREVIEW_SUFFIX
    else:
        low["inputs"].update(mode="reuse_completed", selected_artifact=parent["artifact_path"],
                             selected_sha256=parent["artifact_sha256"])
        # The user asked for a new HIGH render from that exact LOW take.
        high = graph[sampling["high_output_node"]]
        if high["class_type"] == "MiniMaxH3StageReuseEXPT8":
            high["inputs"]["mode"] = "refresh"
        built["report"]["low_parent"] = dict(parent)
    built["report"]["take_operation"] = operation
    return built
