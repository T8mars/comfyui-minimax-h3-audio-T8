"""Display an existing measurement receipt without changing the workflow."""

import json

from comfy_api.latest import io

from .acceleration_diagnostics import as_text, parse_runtime_diagnostics


class MiniMaxH3RuntimeDiagnosticsT8Advanced(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3RuntimeDiagnosticsT8Advanced",
            display_name="H3 Runtime Diagnostics / H3 运行分阶段诊断 (T8)",
            description="读取计时收据，区分请求、实际执行和未测项目。不触发采样、不更改模型、后端、缓存或用户设置。",
            category="T8/MiniMax H3/Diagnostics",
            is_output_node=True,
            inputs=[io.String.Input("measurement_json", multiline=True)],
            outputs=[io.String.Output("readable_report"), io.String.Output("report_json")],
        )

    @classmethod
    def execute(cls, measurement_json):
        report = parse_runtime_diagnostics(measurement_json)
        text = as_text(report)
        return io.NodeOutput(text, json.dumps(report, ensure_ascii=False, indent=2), ui={"text": [text]})
