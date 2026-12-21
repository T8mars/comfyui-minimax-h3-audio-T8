"""Explicit matrix of mutually comparable test arms; this never sets workflow defaults."""
from __future__ import annotations

import json
from pathlib import Path
from collections import Counter

from .acceleration_evidence import assess_repeats


def make_schedule(names, repeats=3):
    arms = names.split(",")
    if type(repeats) is not int or repeats < 1 or len(set(arms)) != len(arms):
        raise ValueError("Use distinct arms and a positive repeat count")
    options = {"native": {}, "core-spark": {"attention": "core-spark"}, "core-sol": {"attention": "core-sol"},
               "core-sla": {"attention": "core-sla"},
               "h11": {"attention": "h11"}, "forecast": {"forecast": True},
               "refresh1": {"reference_refresh": 1}, "refresh2": {"reference_refresh": 2}}
    for rows in (0, 1024, 2048, 4096):
        for heads in (1, 2, 4):
            if not rows and heads == 1:
                continue
            name = (f"r{rows}" if rows else "") + (f"h{heads}" if heads != 1 else "")
            options[name] = dict(rows=rows, heads=heads)
    # h1 uses the identical T8 block wrapper without splitting heads. h2f2 restores
    # two FFN calls on long inputs; Core may otherwise split them only on the native arm.
    options.update(h1=dict(memory_forward=True), h2f2=dict(heads=2, ffn=2), h1f2=dict(memory_forward=True, ffn=2),
                   onecast=dict(one_cast=True), h2onecast=dict(heads=2, one_cast=True))
    for backend in ("core-spark", "core-sol"):
        options[backend + "-reuse"] = dict(attention=backend, reuse_producer_cast=True)
    if set(arms) - set(options):
        raise ValueError(f"Choose from {sorted(options)}")
    schedule = []
    for iteration in range(repeats + 1):
        offset = iteration % len(arms)
        for name in arms[offset:] + arms[:offset]:
            settings = dict(rows=0, heads=1, ffn=1, memory_forward=False, one_cast=False, reuse_producer_cast=False,
                            attention="core-default", reference_refresh=0, forecast=False)
            settings.update(options[name])
            schedule.append((name, "cold" if iteration == 0 else "warm", settings))
    return schedule


def observed_routes(extra):
    calls = extra.get("python_returns", {})
    qkv = [n for k, n in calls.items() if k.startswith("qkv.")]
    rows = extra.get("int8", {})
    ffn = [n for k, n in calls.items() if k.startswith("ffn.fc1.")]
    return dict(ffn_projections=sum(ffn) if ffn else None, qkv_layers_observed=len(qkv), projections_per_layer_histogram=dict(Counter(qkv)),
                forward_count=calls.get("dit"), weight_patch_calls=calls.get("lora.weights"),
                runtime_lora_calls=calls.get("lora.bypass"),
                attention_calls={k:v for k,v in calls.items() if k.startswith("attention.")},
                sparse_routing={k:v for k,v in calls.items() if k.startswith("routing.")},
                quantized_accepted=calls.get("quantized_input"), quantized_delegated=calls.get("quantized_input:delegated"),
                int8_chunks=sum(item["chunks"] for item in rows.get("calls", {}).values()),
                delegated=dict(Counter(key.split(":")[-1] for key in rows.get("delegated", []))),
                scope="python_dispatch_not_a_kernel_profile")


def snapshot_keys(item):
    """Reject two equally truncated runs. No recovery/checkpoint files belong in this list."""
    nfe = item["workload"]["nfe"]
    if type(nfe) is not int or nfe < 1:
        raise ValueError("Invalid nominal step count")
    keys = ["input_noise"]
    for i in sorted({1, nfe // 2 + 1, nfe}):
        keys.extend((f"step{i:03d}_state", f"step{i:03d}_denoised"))
    if item["experiment"].get("snapshots") != keys:
        raise ValueError("Incomplete snapshot coverage")
    return [*keys, "final"]


def campaign_receipts(folder):
    """Honor the schedule written before the first run, including repeats not yet started."""
    directory = Path(folder)
    manifest = directory / "campaign.json"
    children = sorted((p for p in directory.iterdir() if p.is_dir() and p.name.split("-")[0].isdigit()),
                      key=lambda p: int(p.name.split("-")[0]))
    if manifest.is_file():
        plan = json.loads(manifest.read_bytes())
        schedule = make_schedule(plan["series"], plan["repeats"])
    else:
        # Older isolated probes have only numbered result directories.
        names = [p.name.split("-", 2)[2] for p in children if "-cold-" in p.name]
        if not names or len(children) % len(names) or len(children) < 4 * len(names):
            raise ValueError("Incomplete campaign")
        schedule = make_schedule(",".join(names), len(children) // len(names)-1)
    if len(children) != len(schedule):
        raise ValueError("Incomplete campaign")
    for i, (path, (arm, state, settings)) in enumerate(zip(children, schedule)):
        if path.name != f"{i:02d}-{state}-{arm}" or not (path / "receipt.json").is_file():
            raise ValueError(f"Incomplete or misordered run: {path.name}")
        item = json.loads((path / "receipt.json").read_bytes())
        extra = item["experiment"]
        if (item["cache_state"], extra["arm"]) != (state, arm):
            raise ValueError("Mislabeled campaign arm")
        for k, value in settings.items():
            field = "requested_attention" if k == "attention" else k
            if extra.get(field, False if k in ("memory_forward", "one_cast", "reuse_producer_cast") else None) != value:
                raise ValueError(f"Mismatched {k} in {path.name}")
        yield path, item


def route_changes(base, runs):
    """A wrapper can change feed-forward passes as well as attention; never attribute combined effects."""
    def facts(record):
        trace = observed_routes(record["experiment"])
        return {k: trace.get(k) for k in ("qkv_layers_observed", "projections_per_layer_histogram",
                "ffn_projections", "weight_patch_calls", "quantized_accepted", "quantized_delegated",
                "attention_calls", "runtime_lora_calls")}

    pairs = [(facts(a), facts(b)) for (a,_), (b,_) in zip(base, runs)]
    changes = sorted({k for a, b in pairs for k in a if a[k] != b[k]})
    bundled = any(k not in {"attention_calls"} for k in changes)
    return dict(changed_counters=changes, bundled_effect=bundled,
                scope="entire_tested_route_only", single_kernel_speedup=False)


def read_campaign(folder):
    """No ranking of partial experiments, cold starts, cached graph outputs or differing hardware."""
    from safetensors.torch import load_file
    from .acceleration_evidence import compare_av
    directory = Path(folder)
    groups = {}
    cold = []
    for child, item in campaign_receipts(directory):
        extra = item["experiment"]
        arm = extra["arm"]
        if item["cache_state"] == "cold":
            cold.append((arm, item["elapsed_seconds"]))
        else:
            groups.setdefault(arm, []).append((item, child))
    if "native" not in groups or set(groups) != {x[0] for x in cold}:
        raise ValueError("Incomplete campaign")
    base = groups["native"]
    result = {}
    for arm, runs in groups.items():
        timing = assess_repeats([v[0] for v in base], [v[0] for v in runs],
                                approximate=arm in ("forecast", "refresh2", "core-spark", "core-sol", "core-sla", "h11",
                                                    "core-spark-reuse", "core-sol-reuse"))
        comparison = []
        for (ref, left), (candidate, right) in zip(base, runs):
            names = [key + ".safetensors" for key in snapshot_keys(ref)]
            if snapshot_keys(candidate) != snapshot_keys(ref):
                raise ValueError("Mismatched snapshots")
            comparison.append({n: compare_av(load_file(left/n), load_file(right/n)) for n in names})
        result[arm] = dict(timing=timing, numeric=comparison, attribution=route_changes(base, runs),
                           eligibility=decision(runs, base, comparison, timing),
                           routes=[observed_routes(i['experiment']) for i, _ in runs])
    return dict(warm=result, excluded_warmups=cold, quality_accepted=False)


def decision(runs, base, comparisons, timing):
    """Explain why a direct speed claim would be invalid, even for a fast arm."""
    reasons = set()
    signatures = set()
    for record, _ in [*base, *runs]:
        info = record['experiment']
        placements = info.get("residency", {}).get("placements", [])
        if not placements:
            reasons.add("placement_unobserved")
        else:
            signatures.add(tuple(row["placement_sha256"] for row in placements))
        if not info.get("python_returns", {}).get("dit"):
            reasons.add("forward_unobserved")
    if len(signatures) > 1:
        reasons.add("weight_placement_changed")
    for record, _ in runs:
        e = record["experiment"]
        routes = observed_routes(e)
        if e.get("rows") and not routes["int8_chunks"]:
            reasons.add("row_chunk_zero_hits")
        if e.get("heads", 1) > 1:
            count = sum(routes["attention_calls"].values())
            if not routes["qkv_layers_observed"] or count < e["heads"] * routes["qkv_layers_observed"] * (routes["forward_count"] or 0):
                reasons.add("head_split_unproven")
        if e.get("ffn", 1) > 1:
            minimum = e["ffn"] * routes["qkv_layers_observed"] * (routes["forward_count"] or 0)
            if not minimum or (routes["ffn_projections"] or 0) < minimum:
                reasons.add("ffn_split_unproven")
        if e.get("reuse_producer_cast") and not e.get("producer_session", {}).get("reused_casts"):
            reasons.add("producer_reuse_zero_hits")
        if e.get("one_cast") and not e.get("one_cast_session", {}).get("layers", {}).get("direct"):
            reasons.add("one_cast_zero_hits")
        if e.get("forecast") and not e.get("gate_session", {}).get("predicted"):
            reasons.add("prediction_zero_hits")
        if e.get("reference_refresh",0) > 1 and not e.get("reference",{}).get("approximate_block_hits"):
            reasons.add("reference_zero_hits")
        if e.get("requested_attention") in ("core-spark", "core-sol", "core-sla"):
            if not routes["attention_calls"].get("attention.sparse_h3"):
                reasons.add("sparse_delegated_or_unobserved")
        if e.get("requested_attention") == "h11" and not e.get("h11",{}).get("actual_sparse_calls"):
            reasons.add("h11_zero_hits")
    for checks in comparisons:
        if not checks.get("input_noise.safetensors",{}).get("numeric_pass"):
            reasons.add("input_noise_changed_or_missing")
        if not all(row["numeric_pass"] for row in checks.values()):
            reasons.add("not_bit_exact")
    if not timing["meets_time_target"]:
        reasons.add("time_target_or_repeatability_not_met")
    return {"eligible_as_exact_time_candidate": not reasons, "reasons":sorted(reasons),
            "auto_enable":False, "quality_accepted":False}
