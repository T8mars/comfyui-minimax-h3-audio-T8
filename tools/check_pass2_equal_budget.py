#!/usr/bin/env python3
"""Audit two existing H3 PASS 2 runs without changing a model or a sampler."""

import argparse
import json
import math
from pathlib import Path


SAMPLER = "MiniMaxH3ChunkedTwoPassUpscaleT8Advanced"
PLAN = "MiniMaxH3ChunkedTwoPassMaskedLowSigmaPlanT8Advanced"
PLAN_AXIS_FIELDS = {"spatial_strategy", "temporal_strategy", "tile_width", "tile_height",
                    "spatial_overlap", "spatial_fade", "temporal_chunk_frames", "temporal_overlap_frames"}
ARTIFACT_FIELDS = {
    "MiniMaxH3NativeLatentCheckpointSaveT8Advanced": {"filename_prefix", "checkpoint_id"},
    "MiniMaxH3ShotStabilityDeliveryT8": {"filename_prefix"},
}
MATCH = ("source_sha", "source_latent_sha", "checkpoint_sha", "model", "lora", "upscaler",
         "scale", "seed", "prompt", "sigma_values")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def match_graphs(before, after):
    _require(before.keys() == after.keys(), "Compared graphs must use the same executable nodes")
    found = []
    for node, left in before.items():
        right = after[node]
        kind = left["class_type"]
        _require(kind == right["class_type"], f"Compared graphs differ in node type at {node}")
        a, b = left["inputs"], right["inputs"]
        _require(a.keys() == b.keys(), f"Compared graphs differ in input ports at {node}")
        allowed = PLAN_AXIS_FIELDS if kind == PLAN else ARTIFACT_FIELDS.get(kind, ())
        for field in a:
            if a[field] != b[field]:
                _require(field in allowed, f"Compared graphs differ outside the plan budget at {node}.{field}")
                if kind == PLAN:
                    found.append(field)
    return sorted(found)


def _axis(starts, spans, limit):
    _require(len(starts) == len(spans) and starts and starts[0] == 0,
             "Tile axis must cover from its origin")
    end = 0
    for start, length in zip(starts, spans, strict=True):
        _require(type(start) is int and type(length) is int and 0 <= start <= end
                 and end < start + length <= limit, "Tile axis has a hole, invalid bounds or redundant tile")
        end = start + length
    _require(end == limit, "Tile axis did not reach the canvas edge")
    return sum(spans)


def measure_arm(record, events, high_node, prompt_id):
    run, out = record["execution"], record["delivery"]
    w, h = out["native_raster"]
    _require(out["fps"] == 24 and min(w, h) > 0 and w % 16 == h % 16 == 0,
             "Both runs need native aligned H3 geometry at 24 fps")
    steps = run["refine_nfe"]
    _require(type(steps) is int and steps > 0 and steps == len(record["sigma_values"]) - 1,
             "Reported refine intervals do not match the actual sigma recipe")
    _require(run["status"] == "completed" and run["audio_preserved_by_identity"]
             and out["native_frames"] == run["source_frame_count"],
             "Require successful execution with identical H3 audio and unchanged frame count")
    global_noise = run["global_noise"]
    noise_shape = global_noise["target_video_noise_shape"]
    _require(global_noise["generate_noise_calls"] == 1 and record["seed"] == global_noise["seed"]
             and noise_shape[-2:] == [h // 16, w // 16], "Use the single globally seeded noise field")
    tiled = run["tiles"]
    _require(len(run["segments"]) == len(tiled) == run["segment_count"] and len(tiled) >= 1,
             "Expected native tile trace for every observed temporal segment")
    volume, audio_positions, pieces, previous_end = 0, 0, 0, 0
    scale_spans = 0
    for index, (segment, tile) in enumerate(zip(run["segments"], tiled, strict=True)):
        _require(tile["segment_index"] == segment["index"] == index,
                 "Tile trace is not ordered with its temporal segments")
        start, end = segment["video_tokens"]
        _require(type(start) is int and type(end) is int and 0 <= start <= previous_end < end <= noise_shape[2],
                 "Native temporal windows left a gap or emitted redundant data")
        audio_start, audio_end = segment["audio_tokens_read_only"]
        _require(type(audio_start) is int and type(audio_end) is int and 0 <= audio_start < audio_end,
                 "Missing native audio timeline")
        rows = _axis(tile["rows"], tile["row_sizes"], h // 16)
        cols = _axis(tile["cols"], tile["col_sizes"], w // 16)
        count = len(tile["rows"]) * len(tile["cols"])
        volume += rows * cols * (end - start)
        audio_positions += (audio_end - audio_start) * count
        pieces += count
        scale_spans += end - start
        previous_end = end
    _require(previous_end == noise_shape[2], "Last window does not cover the native tail")
    # Core progress is per Euler interval for this explicit recipe; do not infer
    # the actual callback count just from a connected SIGMAS node.
    marks = [x for x in events if x["event"]["data"].get("prompt_id") == prompt_id]
    tick = [x["event"]["data"]["value"] for x in marks
            if x["event"]["type"] == "progress" and str(x["event"]["data"].get("node")) == str(high_node)
            and x["event"]["data"].get("max") == steps]
    _require(tick == list(range(1, steps + 1)) * pieces,
             f"Observed refine callbacks differ from the Euler/tile report: {tick!r}")
    at = [x["epoch_ms"] for x in marks if x["event"]["type"] == "executing"]
    stage = next((i for i, x in enumerate([x for x in marks if x["event"]["type"] == "executing"])
                  if str(x["event"]["data"].get("node")) == str(high_node)), None)
    stage_ms = None if stage is None or stage + 1 >= len(at) else at[stage + 1] - at[stage]
    return dict(refine_intervals=steps, piece_count=pieces, euler_callbacks=len(tick),
                global_noise_count=1, video_latent_position_steps=volume * steps,
                audio_position_steps=audio_positions * steps, learned_upscale_input_temporal_tokens=scale_spans,
                learned_upscale_window_count=len(tiled), stage_ms_observed=stage_ms)


def compare(before, after, graph_before, graph_after, events_before, events_after, *,
            before_node, after_node, before_id, after_id, max_drift=.02):
    _require(type(max_drift) in (float, int) and math.isfinite(max_drift) and 0 <= max_drift < 1,
             "Budget tolerance must be a finite fraction")
    _require(all(k in before and before[k] == after.get(k) for k in MATCH),
             "Source, verified LOW, models, prompt, scale, seed and sigmas must match")
    a, b = before["delivery"], after["delivery"]
    _require((a["native_raster"], a["native_frames"], a["fps"]) == (b["native_raster"], b["native_frames"], b["fps"])
             and a["master"]["decoded_pcm"] == b["master"]["decoded_pcm"] and a["master"]["decoded_pcm"] is not None,
             "Canvas, frame clock and original decoded PCM must match")
    _require(before["execution"]["global_noise"] == after["execution"]["global_noise"],
             "Full target AV noise contract must match")
    changes = match_graphs(graph_before, graph_after)
    _require(changes, "The two arms must actually use different chunk plans")
    x = measure_arm(before, events_before, before_node, before_id)
    y = measure_arm(after, events_after, after_node, after_id)
    _require(x["euler_callbacks"] == y["euler_callbacks"], "The GPU paths did different numbers of Euler intervals")
    delta = abs(1 - y["video_latent_position_steps"] / x["video_latent_position_steps"])
    _require(delta <= max_drift, "Video latent-position budget differs more than the declared tolerance")
    return dict(schema="t8.h3.equal-pass2-budget/v1", plan_fields_changed=changes, baseline=x, variant=y,
                video_budget_fraction_delta=delta, max_video_budget_delta=max_drift,
                exact_flops_or_equal_seconds_claim=False, passed=True)


def audit(arm):
    def load(name):
        return json.loads((arm / name).read_text(encoding="utf-8-sig"))

    expected = load("output_nodes.json")
    api = load("workflow.api.json")
    selected = expected["high"]
    _require(api[selected]["class_type"] == SAMPLER, "Progress node is not the native T8 chunked execution")
    return load("verified.json"), api, load("events.json"), selected, load("submitted.json")["prompt_id"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("baseline", type=Path, help="Folder containing a completed native workflow and its observations")
    cli.add_argument("variant", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--max-drift", type=float, default=.02)
    ns = cli.parse_args()
    a, b = audit(ns.baseline), audit(ns.variant)
    info = compare(a[0], b[0], a[1], b[1], a[2], b[2], before_node=a[3], after_node=b[3],
                   before_id=a[4], after_id=b[4], max_drift=ns.max_drift)
    with ns.output.open("x", encoding="utf-8") as handle:
        json.dump(info, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
