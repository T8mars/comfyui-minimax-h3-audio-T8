"""Read-only phase diagnostics for the existing H3 measurement receipts."""

from __future__ import annotations

from copy import deepcopy
from html import escape
import json
import math


SCHEMA = "t8.h3.runtime_diagnostics.v1"
CAPTURE_SCHEMA = "t8.h3.runtime_observations.v1"
MEASUREMENT_SCHEMA = "t8.h3.acceleration.measurement.v1"

# The metric names specify the unit and sampling boundary, not just the device.
METRICS = {
    "torch_peak_allocated_bytes": ("阶段 CUDA 分配峰值", "bytes"),
    "torch_peak_reserved_bytes": ("阶段 CUDA 保留峰值", "bytes"),
    "process_rss_bytes": ("进程内存（阶段末采样）", "bytes"),
    "dit_resident_before_bytes": ("DiT 入采样前已加载", "bytes"),
    "dit_resident_after_bytes": ("DiT 采样后已加载", "bytes"),
    "dit_weight_total_bytes": ("DiT 权重总量（Core 估计）", "bytes"),
    "dit_transfer_bytes": ("DiT 实际传输字节", "bytes"),
    "video_host_buffer_bytes": ("主存已解码帧张量", "bytes"),
    "audio_host_buffer_bytes": ("主存已解码音频张量", "bytes"),
    "packaged_file_bytes": ("输出文件字节", "bytes"),
    "decoded_video_frames": ("回读视频帧", "count"),
    "actual_forwards": ("实际 DiT 前向", "count"),
    "sparse_attention_calls": ("稀疏注意力实际调用", "count"),
    "dense_attention_calls": ("稠密注意力实际调用", "count"),
    "fallback_calls": ("观测到的回退次数", "count"),
    "conditioning_cache_hit": ("条件张量缓存命中", "bool"),
    "conditioning_encoder_calls": ("提示词编码调用", "count"),
    "graph_cache_hit": ("完整图输出缓存命中", "bool"),
    "attention_dispatch": ("实际注意力入口（非 CUDA 内核名）", "text"),
    "fallback_reason": ("实际回退原因", "text"),
    "residency_action": ("驻留准备动作", "text"),
    "packaging_backend": ("实际封装入口", "text"),
    "verification_result": ("制品回读", "text"),
}
REQUESTS = {
    "attention_backend": "请求注意力后端",
    "residency_policy": "请求权重驻留策略",
    "conditioning_cache": "请求条件缓存",
}
STATUSES = {
    "observed": "已观测", "not_measured": "未测", "unsupported": "入口未暴露",
    "not_applicable": "不适用", "failed": "观测失败",
}
STAGE_EXPECTATIONS = {
    "residency_prepare": ("residency_action",),
    "conditioning": ("conditioning_cache_hit", "conditioning_encoder_calls"),
    "sampling": ("actual_forwards", "attention_dispatch", "dense_attention_calls",
                 "sparse_attention_calls", "fallback_calls", "fallback_reason",
                 "dit_weight_total_bytes", "dit_resident_before_bytes",
                 "dit_resident_after_bytes", "dit_transfer_bytes"),
    "video_vae": ("video_host_buffer_bytes",),
    "audio_vae": ("audio_host_buffer_bytes",),
    "trim_and_delivery": ("packaging_backend", "packaged_file_bytes"),
    "verify_output": ("decoded_video_frames", "verification_result"),
}
GLOBAL_EVIDENCE = ("graph_cache_hit",)


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be nonempty text")
    return value.strip()


def _reading(name, value, source, reason, status):
    if name not in METRICS or status not in STATUSES:
        raise ValueError(f"Unknown diagnostic name/status: {name!r}/{status!r}")
    unit = METRICS[name][1]
    source = _text(source, "Observation source")
    if status != "observed":
        if value is not None:
            raise ValueError("Unobserved metrics cannot contain a numeric/default value")
        reason = _text(reason, "Reason for missing observation")
    elif unit in ("bytes", "count"):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    elif unit == "bool":
        if type(value) is not bool:
            raise ValueError(f"{name} must be a boolean")
    else:
        value = _text(value, name)
    return dict(name=name, status=status, value=value, unit=unit, source=source,
                reason=None if reason is None else _text(reason, "Reason"))


class DiagnosticCapture:
    def __init__(self, requested):
        if not isinstance(requested, dict) or requested.keys() - REQUESTS.keys():
            raise ValueError("Unknown requested runtime policy")
        self.request = {name: _text(value, name) for name, value in requested.items()}
        self.rows = {}

    def record(self, phase_index, name, value, *, source, reason=None, status="observed"):
        if type(phase_index) is not int or phase_index < 0:
            raise ValueError("Phase index must identify one actual occurrence")
        reading = _reading(name, value, source, reason, status)
        slot = (phase_index, name)
        if slot in self.rows:
            raise ValueError(f"Duplicate observation for phase {phase_index}: {name}")
        self.rows[slot] = dict(phase_index=phase_index, **reading)

    def evidence(self):
        return dict(schema=CAPTURE_SCHEMA, requested=dict(self.request),
                    readings=deepcopy(list(self.rows.values())))


def _unknown(name):
    return _reading(name, None, "输入收据", "未提供该时段的观测；不是 0", "not_measured")


def build_runtime_diagnostics(receipt):
    if not isinstance(receipt, dict) or receipt.get("schema") != MEASUREMENT_SCHEMA:
        raise ValueError("Use an H3 acceleration measurement receipt")
    stages = receipt.get("stages")
    if not isinstance(stages, list) or not stages:
        raise ValueError("At least one real phase is required")
    if receipt.get("cache_state") not in ("cold", "warm") or type(receipt.get("cache_hit")) is not bool:
        raise ValueError("Invalid measurement cache scope")
    if receipt.get("status") not in ("complete", "failed"):
        raise ValueError("Invalid measurement status")
    capture = receipt.get("diagnostics")
    if capture is not None:
        if not isinstance(capture, dict) or capture.get("schema") != CAPTURE_SCHEMA:
            raise ValueError("Unknown runtime observation receipt")
        data = DiagnosticCapture(capture.get("requested"))
        rows = capture.get("readings")
        if not isinstance(rows, list):
            raise ValueError("Observations must be an ordered list")
        for row in rows:
            if (not isinstance(row, dict) or type(row.get("phase_index")) is not int
                    or not 0 <= row["phase_index"] < len(stages)):
                raise ValueError("Observation points to a missing phase")
            data.record(row["phase_index"], row.get("name"), row.get("value"),
                        status=row.get("status"), source=row.get("source"), reason=row.get("reason"))
            if row.get("unit") != data.rows[row["phase_index"], row["name"]]["unit"]:
                raise ValueError("Observation unit does not match its metric")
    else:
        data = DiagnosticCapture({})
    sections, issues = [], []
    seen = set()
    for i, stage in enumerate(stages):
        if not isinstance(stage, dict) or stage.get("status") not in ("complete", "failed"):
            raise ValueError("Invalid measurement phase")
        name = _text(stage.get("name"), "Phase")
        seconds = stage.get("seconds")
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Phase duration must be finite and nonnegative")
        by_name = {metric: {k: v for k, v in row.items() if k != "phase_index"}
                   for (occurrence, metric), row in data.rows.items() if occurrence == i}
        for metric in (*STAGE_EXPECTATIONS.get(name, ()), "torch_peak_allocated_bytes", "torch_peak_reserved_bytes"):
            by_name.setdefault(metric, _unknown(metric))
        seen.update(by_name)
        anchor = f"phase-{i + 1}"
        sections.append(dict(anchor=anchor, name=name, seconds=seconds, status=stage["status"], readings=list(by_name.values())))
        if stage["status"] == "failed":
            issues.append(dict(anchor=anchor, label=f"{name} 执行失败；查看原始错误"))
        for metric in by_name.values():
            if metric["status"] == "failed" or (
                metric["status"] == "observed" and metric["name"] == "fallback_calls" and metric["value"] > 0
            ):
                issues.append(dict(anchor=anchor, label=METRICS[metric["name"]][0] + "：" +
                                   str(metric["reason"] or metric["value"])))
    total = receipt.get("elapsed_seconds")
    accounted = math.fsum(s["seconds"] for s in sections)
    if type(total) not in (int, float) or not math.isfinite(total) or total <= 0 or accounted > total + 1e-8:
        raise ValueError("Phase durations overlap or exceed total wall time")
    if any(s["status"] == "failed" for s in sections) and receipt["status"] == "complete":
        raise ValueError("A failed phase cannot be reported as a complete run")
    requested = {key: {"label": REQUESTS[key], "value": data.request.get(key), "source": "运行请求"}
                 for key in REQUESTS}
    requested_backend = data.request.get("attention_backend")
    for section in sections:
        for obs in section["readings"]:
            if (requested_backend not in (None, "auto") and obs["name"] == "attention_dispatch"
                    and obs["status"] == "observed" and obs["value"] != requested_backend):
                issues.append(dict(anchor=section["anchor"], label="请求后端与观测入口不同；不自动判定为回退"))
    return {
        "schema": SCHEMA, "status": receipt["status"], "workload": deepcopy(receipt.get("workload")),
        "requested": requested, "cache_state": receipt["cache_state"],
        "measurement_graph_cache_hit": receipt["cache_hit"],
        "elapsed_seconds": total, "unassigned_seconds": max(0.0, total - accounted),
        "global_unobserved": [_unknown(m) for m in GLOBAL_EVIDENCE if m not in seen],
        "measurement_runtime": deepcopy(receipt.get("measurement_runtime")), "phases": sections,
        "issues": issues,
        "instrumentation_errors": deepcopy(receipt.get("instrumentation_errors", [])),
        "speedup_claim": False, "quality": "not_evaluated",
    }


def display_reading(row):
    if row["status"] != "observed":
        return STATUSES[row["status"]]
    value = row["value"]
    if row["unit"] == "bytes":
        return f"{value / 1048576:.2f} MiB（{value:,} B）"
    if row["unit"] == "bool":
        return "是" if value else "否"
    return str(value)


def as_text(report):
    lines = [f"H3 运行诊断 · {report['status']} · {report['cache_state']}",
             f"墙钟 {report['elapsed_seconds']:.3f}s；未归段 {report['unassigned_seconds']:.3f}s；不推断加速或画质。"]
    lines.extend(f"{row['label']}：{row['value'] or '未提供'}" for row in report["requested"].values())
    for phase in report["phases"]:
        lines.append(f"\n[{phase['anchor']}] {phase['name']} · {phase['seconds']:.3f}s · {phase['status']}")
        for row in phase["readings"]:
            lines.append(f"  {METRICS[row['name']][0]}：{display_reading(row)} | {row['source']}"
                         + (f" | {row['reason']}" if row["reason"] else ""))
    if report["issues"]:
        lines.append("\n优先检查：" + "；".join(f"{i['anchor']} · {i['label']}" for i in report["issues"]))
    return "\n".join(lines)


def as_html(reports):
    """Standalone, untrusted receipt contents escaped, no scripts or requests."""
    def esc(value):
        return escape(str(value), quote=True)
    blocks = []
    for n, (label, report) in enumerate(reports.items(), 1):
        blocks.append(f'<article id="run-{n}"><h2>{esc(label)}</h2><p>{esc(report["cache_state"])} · '
                      f'{esc(report["status"])} · {report["elapsed_seconds"]:.3f} 秒；'
                      f'未归段 {report["unassigned_seconds"]:.3f} 秒</p><dl>')
        for row in report["requested"].values():
            blocks.append(f'<dt>{esc(row["label"])}</dt><dd>{esc(row["value"] or "未提供")}</dd>')
        blocks.append("</dl>")
        if report["issues"]:
            blocks.append("<p>优先检查：" + " · ".join(
                f'<a href="#run-{n}-{esc(i["anchor"])}">{esc(i["label"])}</a>' for i in report["issues"]) + "</p>")
        links = " · ".join(
            f'<a href="#run-{n}-{esc(p["anchor"])}">{esc(p["name"])}</a>' for p in report["phases"]
        )
        blocks.append(f'<nav aria-label="阶段导航">{links}</nav>')
        for phase in report["phases"]:
            anchor = phase["anchor"]
            blocks.append(f'<section id="run-{n}-{esc(anchor)}"><h3>{esc(phase["name"])} · {phase["seconds"]:.3f} 秒</h3>'
                          '<table><thead><tr><th>观测</th><th>结果</th><th>来源／说明</th></tr></thead><tbody>')
            for row in phase["readings"]:
                source = row["source"] + ("；" + row["reason"] if row["reason"] else "")
                blocks.append(f'<tr><th scope="row">{esc(METRICS[row["name"]][0])}</th>'
                              f'<td>{esc(display_reading(row))}</td><td>{esc(source)}</td></tr>')
            blocks.append("</tbody></table></section>")
        blocks.append("</article>")
    return """<!doctype html><html lang="zh-Hans"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>H3 运行诊断</title>
<style>
:root{color-scheme:dark;background:#10141b;color:#e3ebf1;font:16px/1.55 system-ui}
main{max-width:1000px;margin:auto;padding:24px}a{color:#9ac6fb}
article{background:#191f29;border:1px solid #323c4b;border-radius:10px;padding:18px;margin:16px 0}
table{width:100%;border-collapse:collapse}td,th{padding:.38em;text-align:left;border-bottom:1px solid #324153;overflow-wrap:anywhere}
dt{color:#bcd0e2;font-size:.9em}dd{margin:0 0 .6em}
</style><main><h1>H3 运行诊断</h1><p>未测不等于 0；阶段峰值只指独立进程的 Torch CUDA 分配器。未归段时间不能算为模型优化。报告不评价成片质量。</p>
""" + "\n".join(blocks) + "</main></html>"


def parse_runtime_diagnostics(measurement_json):
    return build_runtime_diagnostics(json.loads(measurement_json))
