"""Present matched D21 receipts without treating a cache hit as DiT acceleration."""

from __future__ import annotations

from html import escape

from .acceleration_diagnostics import as_html, build_runtime_diagnostics, display_reading


MATRIX_SCHEMA = "t8.h3.runtime_matrix.v1"
POLICIES = ("retain_when_core_allows", "evict_before_run")
CACHES = ("recompute_conditioning", "reuse_exact_conditioning")


def _metric(report, name):
    values = [(phase["anchor"], row) for phase in report["phases"]
              for row in phase["readings"] if row["name"] == name and row["status"] == "observed"]
    if len(values) > 1:
        raise ValueError(f"Matrix cell has ambiguous observations of {name}")
    return values[0] if values else (None, None)


def _cell(label, report, index):
    phase, before = _metric(report, "dit_resident_before_bytes")
    _, after = _metric(report, "dit_resident_after_bytes")
    _, cache = _metric(report, "conditioning_cache_hit")
    _, forwards = _metric(report, "actual_forwards")
    _, graph = _metric(report, "graph_cache_hit")
    return {
        "case": label, "anchor": f"run-{index}", "sampling_anchor": f"run-{index}-{phase}" if phase else None,
        "requested_residency": report["requested"]["residency_policy"]["value"],
        "requested_conditioning_cache": report["requested"]["conditioning_cache"]["value"],
        "cold_or_warm": report["cache_state"], "wall_seconds": report["elapsed_seconds"],
        "dit_resident_before": before, "dit_resident_after": after, "conditioning_cache_hit": cache,
        "graph_cache_hit": graph, "actual_forwards": forwards,
    }


def build_runtime_matrix(receipts):
    if not isinstance(receipts, dict) or len(receipts) != 6:
        raise ValueError("The matrix requires two cold primers and four warm receipts")
    phases = {}
    cold, warm = {}, {}
    first = None
    for index, (label, receipt) in enumerate(receipts.items(), 1):
        report = build_runtime_diagnostics(receipt)
        if report["status"] != "complete":
            raise ValueError(f"Cannot count a failed run as a matrix cell: {label}")
        identity = (report["workload"], report["measurement_runtime"])
        if identity[0] is None or identity[1] is None:
            raise ValueError("Matrix cells need actual matching workload and runtime identity")
        if first is not None and identity != first:
            raise ValueError("Different workload/runtime must not be pooled")
        first = identity
        cell = _cell(label, report, index)
        policy, cache = cell["requested_residency"], cell["requested_conditioning_cache"]
        if policy not in POLICIES or cache not in CACHES:
            raise ValueError("Missing matrix request labels")
        if report["measurement_graph_cache_hit"] or (
            cell["graph_cache_hit"] is not None and cell["graph_cache_hit"]["value"]
        ):
            raise ValueError("A reused complete graph is not a measured forward workload")
        forwards = cell["actual_forwards"]
        if forwards is None or forwards["value"] != report["workload"].get("nfe"):
            raise ValueError("Matrix requires evidenced actual forwards for every case")
        hit = cell["conditioning_cache_hit"]
        if hit is None:
            raise ValueError("Matrix requires an observed conditioning hit/miss")
        if report["cache_state"] == "cold":
            if policy in cold or hit["value"]:
                raise ValueError("Cold primer must be a unique miss")
            cold[policy] = cell
        else:
            if (policy, cache) in warm or hit["value"] != (cache == "reuse_exact_conditioning"):
                raise ValueError("Warm cells must be unique with actual requested hit/miss")
            warm[policy, cache] = cell
        phases[label] = report
    if set(cold) != set(POLICIES) or set(warm) != {(p, c) for p in POLICIES for c in CACHES}:
        raise ValueError("Missing cold or warm matrix cell")
    return {
        "schema": MATRIX_SCHEMA, "workload": first[0], "measurement_runtime": first[1],
        "cold": [cold[p] for p in POLICIES],
        "warm": [warm[p, c] for p in POLICIES for c in CACHES],
        "runtime_reports": phases, "speedup_claim": False, "quality": "not_evaluated",
        "interpretation": "Conditioning cache only; all cells executed DiT. Requested retention "
                          "does not guarantee full residency. No OS file cache flush.",
    }


def matrix_html(report):
    def esc(value):
        return escape(str(value), quote=True)

    policy_labels = {
        "retain_when_core_allows": "不主动卸载（由 Core 决定）",
        "evict_before_run": "暖跑前在私有进程主动卸载",
    }
    def fmt(value):
        return esc(display_reading(value) if value is not None else "未测")

    rows = []
    for cell in report["cold"] + report["warm"]:
        run = esc(cell["anchor"])
        sampling = esc(cell["sampling_anchor"] or cell["anchor"])
        rows.append(f'<tr><td><a href="#{run}">{esc(cell["case"])}</a></td>'
                    f'<td>{esc(policy_labels[cell["requested_residency"]])}</td>'
                    f'<td>{fmt(cell["conditioning_cache_hit"])}</td>'
                    f'<td><a href="#{sampling}">{fmt(cell["dit_resident_before"])}'
                    f' → {fmt(cell["dit_resident_after"])}</a></td>'
                    f'<td>{fmt(cell["actual_forwards"])}</td><td>{cell["wall_seconds"]:.3f}s</td></tr>')
    table = (
        '<article id="matrix"><h2>冷启动基线 · 暖跑四格</h2>'
        '<p>冷启动是新进程，不清理系统文件缓存。这里只缓存同一份提示词条件，'
        '每组均重新采样、解码和封装；一次观测不等于加速结论。</p>'
        '<table><thead><tr><th>记录</th><th>请求的驻留动作</th><th>条件缓存实际命中</th>'
        '<th>DiT 权重入采样 → 采样后（Core 读数）</th><th>实际前向</th>'
        '<th>整个流程墙钟</th></tr></thead><tbody>'
        + "".join(rows) + "</tbody></table></article>"
    )
    marker = "</p>\n"
    document = as_html(report["runtime_reports"])
    return document.replace(marker, marker + table, 1)
