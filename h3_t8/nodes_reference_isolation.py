"""Explicit experimental opt-in; no change to the original cache or workflows."""
import json
import logging

from comfy_api.latest import io

CATEGORY = "T8/MiniMax H3/References/Experimental"


class MiniMaxH3ReferenceIsolationEXPT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=cls.__name__, display_name="H3 参考注意力隔离 / Reference Isolation (EXP/T8)",
            category=CATEGORY, is_experimental=True,
            description="off 原模型直通。隔离会改变画面：视觉参考仅看视觉参考，目标仍看全部。"
                        "host_KV 只复用同一隔离拓扑下、同次采样的原精度 K/V；预算不足只取消缓存。"
                        "已有冲突的注意力或模型 forward 会原样执行，详见实际审计。",
            inputs=[io.Model.Input("model"),
                    io.Combo.Input("mode", options=["off", "isolate", "isolate_host_kv"], default="off"),
                    io.Float.Input("host_cache_gib", default=8.0, min=0.0, step=0.5,
                                   tooltip="额外系统内存预算（GiB），不是显存。0 保持隔离、不保留 KV。")],
            outputs=[io.Model.Output("model"), io.String.Output("setup_report")])

    @classmethod
    def execute(cls, model, mode="off", host_cache_gib=8.0):
        if mode == "off":
            return io.NodeOutput(model, '{"schema":"t8.h3_reference_isolation.v1","status":"disabled_identity"}')
        try:
            from .reference_isolation_runtime import configure
        except ImportError as error:
            logging.getLogger(__name__).warning("H3 reference isolation API absent; original MODEL retained: %s", error)
            return io.NodeOutput(model, json.dumps({"status": "delegated", "reason": "packed_h3_api_unavailable"}))
        selected, report = configure(model, mode, host_cache_gib)
        return io.NodeOutput(selected, json.dumps(report, ensure_ascii=False))


class MiniMaxH3ReferenceIsolationAuditEXPT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=cls.__name__, display_name="H3 参考隔离 · 实际审计 / Audit (EXP/T8)",
            category=CATEGORY, is_experimental=True, is_output_node=True,
            description="after_sampling 接实际采样输出。仅报告已执行的隔离、缓存命中、旁路与清理。",
            inputs=[io.Model.Input("model"), io.AnyType.Input("after_sampling")],
            outputs=[io.String.Output("report_json")])

    @classmethod
    def execute(cls, model, after_sampling):
        try:
            from .reference_isolation_runtime import audit
        except ImportError:
            audit = lambda model: {"status": "not_installed", "reason": "packed_h3_api_unavailable"}
        raw = json.dumps(audit(model), ensure_ascii=False)
        return io.NodeOutput(raw, ui={"text": [raw]})

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")


NODES = [MiniMaxH3ReferenceIsolationEXPT8, MiniMaxH3ReferenceIsolationAuditEXPT8]
