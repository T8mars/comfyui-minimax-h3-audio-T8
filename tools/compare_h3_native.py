"""Compare isolated H3 benchmark runs; does not initialize ComfyUI or a GPU."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def speed_summary(item, final):
    """Summarize the actual boundaries, not the requested SPEED policy."""
    import math
    workload, experiment = item["workload"], item["experiment"]
    speed, mode = experiment["speed"], experiment["speed_policy"]
    if mode not in ("full", "fixed", "dense", "online") or speed["status"] != "completed_unvalidated_quality":
        raise ValueError("SPEED did not complete the requested experiment")
    stages = speed["stages"]
    if len(stages) != (1 if mode == "full" else 2):
        raise ValueError("Unexpected SPEED stage count")
    observed = experiment.get("python_returns", {})
    nfe = sum(s["nfe"] for s in stages)
    if not (nfe == speed["nfe"] == speed["steps"] == workload["nfe"] == observed.get("dit")):
        raise ValueError("Use --trace and check actual completed model evaluations")
    if experiment["decoded_frames"] != workload["frames"]:
        raise ValueError("Decoded frame count changed")
    if stages[-1]["canvas"] != [workload["width"], workload["height"]]:
        raise ValueError("Final grid mismatch")
    audio, video = (list(final[name].shape) for name in ("audio", "video"))
    if stages[-1]["video_shape"] != video:
        raise ValueError("Final video latent mismatch")
    details = []
    for i, stage in enumerate(stages):
        rows = stage["packed_cost"]
        steps = stage["nfe"]
        if (stage["stage_index"] != i or type(steps) is not int or steps <= 0
                or len(stage["segment_sigmas"]) != steps + 1
                or not all(math.isfinite(x) for x in stage["segment_sigmas"])):
            raise ValueError("Invalid SPEED interval")
        if stage["audio_shape"] != audio or stage["video_shape"][:-2] != video[:-2]:
            raise ValueError("Stage changed audio or video timeline")
        if rows.get("status") != "reconstructed_from_stage_inputs" or not (
                sum(rows["segments"].values()) == rows["rows_per_step"] > 0
                and rows["rows_times_nfe"] == rows["rows_per_step"] * steps):
            raise ValueError("Incomplete packed row counts")
        seconds, transform = stage["sampling_seconds"], stage.get("dct_seconds", 0)
        if not (0 < seconds < math.inf and 0 <= transform < math.inf):
            raise ValueError("Missing stage timing")
        details.append(dict(canvas=stage["canvas"], nfe=steps, ref_rows=rows["segments"].get("ref_img", 0),
                            rows_times_nfe=rows["rows_times_nfe"], sampling_seconds=seconds,
                            transform_seconds=transform, sigmas=stage["segment_sigmas"]))
    issues = []
    sparse = observed.get("attention.sparse_h3", 0)
    if experiment["requested_attention"] != "core-default" and not sparse:
        issues.append("sparse_zero_hits")
    reduction = stages[0].get("reference_reduction", {})
    if mode == "dense":
        if reduction.get("reason") != "reduced":
            issues.append("reference_reduction_bypassed")
        elif (not reduction["before"] > reduction["after"] > 0 or
              [reduction["after"], reduction["before"]] != [s["ref_rows"] for s in details]):
            raise ValueError("Dense reference reduction or restoration mismatch")
    switch = stages[0].get("online_switch", {})
    if mode == "online" and not switch.get("delayed"):
        issues.append("fixed_boundary_retained")
    return dict(mode=mode, stages=details, packed_rows_times_nfe=sum(s["rows_times_nfe"] for s in details),
                reference_reduction=reduction, online_switch=switch, sparse_calls=sparse, observations=issues)


def speed_pair(rows, final, compare_av, timing):
    left, right = [speed_summary(i, f) for i, f in zip(rows, final)]
    if rows[0]["experiment"]["speed"]["noise_contract"] != rows[1]["experiment"]["speed"]["noise_contract"]:
        raise ValueError("SPEED noise recipes differ")
    if {left["mode"], right["mode"]} == {"fixed", "dense"}:
        if [(s["canvas"], s["sigmas"]) for s in left["stages"]] != [
                (s["canvas"], s["sigmas"]) for s in right["stages"]]:
            raise ValueError("Dense reference comparison changed the grid schedule")
    return dict(single_run_only=True, timing=timing, baseline=left, candidate=right,
                comparisons={"final":compare_av(*final)}, same_noise=None,
                scope="Same seeded recipe, not a claim of identical noise across grids or intermediate equivalence",
                quality_accepted=False, speedup_validated=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path, help="Series folder, or a single baseline run")
    parser.add_argument('candidate', nargs='?', type=Path, help="For cold diagnostics only")
    parser.add_argument('--output', required=True, type=Path, help="New report path")
    opts = parser.parse_args()

    import torch
    torch.set_num_threads(2)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from h3_t8.acceleration_campaign import read_campaign, snapshot_keys
    if opts.candidate is None:
        report = read_campaign(opts.reference)
        for name, item in report["warm"].items():
            timing = item["timing"]
            exact = all(all(check["numeric_pass"] for check in run.values()) for run in item["numeric"])
            print(name, "warm median", round(timing["candidate"]["median_seconds"], 2), "s",
                  "exact for all recorded A/V pairs:", exact,
                  "eligible:", item["eligibility"]["eligible_as_exact_time_candidate"],
                  "changed counters:", item["attribution"]["changed_counters"])
    else:
        from h3_t8.acceleration_evidence import compare_av
        from h3_t8.acceleration_measurement import compare_equal_workload
        from safetensors.torch import load_file
        paths = [opts.reference, opts.candidate]
        rows = [json.loads((path / 'receipt.json').read_bytes()) for path in paths]
        timing = compare_equal_workload(*rows)
        if any("speed_policy" in row["experiment"] for row in rows):
            if not all("speed_policy" in row["experiment"] for row in rows):
                raise ValueError("Only compare SPEED runs with other SPEED runs")
            report = speed_pair(rows, [load_file(path / "final.safetensors") for path in paths], compare_av, timing)
            for key in ("baseline", "candidate"):
                arm = report[key]
                print(key, arm["mode"], "rows × NFE:", arm["packed_rows_times_nfe"], arm["observations"])
        else:
            report = compare_snapshots(paths, rows, timing, compare_av, load_file, snapshot_keys)
    with opts.output.open('x', encoding="utf8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def compare_snapshots(paths, rows, timing, compare_av, load_file, snapshot_keys):
    if any(not row["experiment"].get("snapshots") for row in rows):
        raise ValueError("Use --snapshots on both arms to check noise, intermediate and final states")
    names = [snapshot_keys(row) for row in rows]
    if names[0] != names[1]:
        raise ValueError("Snapshot list mismatch")
    comparisons = {key:compare_av(*(load_file(path / (key + ".safetensors")) for path in paths))
                   for key in names[0]}
    report = dict(single_run_only=True, timing=timing, comparisons=comparisons,
                  same_noise=comparisons["input_noise"]["numeric_pass"], quality_accepted=False)
    for k, v in comparisons.items():
        print(k, "exact:", v["numeric_pass"])
    return report


if __name__ == "__main__":
    main()
