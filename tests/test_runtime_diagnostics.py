from copy import deepcopy
from html.parser import HTMLParser
import json
from types import SimpleNamespace

import pytest

from h3_audio_t8_pkg.acceleration_diagnostics import (
    DiagnosticCapture, as_html, build_runtime_diagnostics, display_reading,
)
from h3_audio_t8_pkg.acceleration_diagnostics_report import (
    CACHES, POLICIES, build_runtime_matrix, matrix_html,
)
from h3_audio_t8_pkg.acceleration_measurement import Measurement, SynchronizedCudaMeasurement
from h3_audio_t8_pkg.nodes_runtime_diagnostics import MiniMaxH3RuntimeDiagnosticsT8Advanced
from test_acceleration_measurement import Clock, measured, workload
from test_acceleration_synchronized_measurement import FakeCuda, identity


def _make(cold=False, retain=True, cache=False, backend="attention_pytorch", fallback=0):
    clock = Clock()
    meter = Measurement(workload(), cache_state="cold" if cold else "warm", clock=clock)
    meter.attach_diagnostics({
        "attention_backend": backend,
        "residency_policy": POLICIES[not retain],
        "conditioning_cache": CACHES[cache],
    })
    with meter.stage("conditioning"):
        meter.record_diagnostic("conditioning_cache_hit", cache and not cold, source="exact runtime key")
        meter.record_diagnostic("graph_cache_hit", False, source="direct calls")
        clock.value = 1.
    with meter.stage("sampling"):
        meter.record_diagnostic("actual_forwards", workload()["nfe"], source="DiT module hook")
        meter.record_diagnostic("attention_dispatch", "attention_pytorch", source="actual H3 dispatcher")
        meter.record_diagnostic("fallback_calls", fallback, source="explicit delegate", reason="<script>x</script>" if fallback else None)
        meter.record_diagnostic("dit_transfer_bytes", None, source="Core loaded_size()", status="unsupported",
                                reason="Residency snapshot is not a transfer counter")
        meter.record_diagnostic("dit_resident_before_bytes", 192 if retain and not cold else 0, source="Core loaded_size()")
        clock.value = 3.
    with meter.stage("video_vae"):
        meter.record_diagnostic("video_host_buffer_bytes", 3500, source="Returned CPU tensor only")
        clock.value = 5.
    with meter.stage("verify_output"):
        meter.record_diagnostic("decoded_video_frames", 56, source="independent decode")
        clock.value = 5.5
    clock.value = 6.
    return {**meter.finish(), "measurement_runtime": identity()}


def test_old_receipt_roundtrips_and_has_no_fabricated_metrics():
    old = measured()
    assert "diagnostics" not in old
    report = build_runtime_diagnostics(old)
    assert report["speedup_claim"] is False and report["quality"] == "not_evaluated"
    assert report["requested"]["attention_backend"]["value"] is None
    assert report["global_unobserved"][0]["value"] is None
    assert report["phases"][0]["readings"][0]["status"] == "not_measured"
    assert report["phases"][0]["readings"][0]["value"] is None
    node = MiniMaxH3RuntimeDiagnosticsT8Advanced.execute(json.dumps(old))
    assert "未测" in node.result[0] and json.loads(node.result[1]) == report


def test_sources_and_occurrence_links_separate_zero_missing_and_fallback():
    report = build_runtime_diagnostics(_make(backend="sage requested", fallback=2))
    sampling = report["phases"][1]
    rows = {row["name"]: row for row in sampling["readings"]}
    assert rows["actual_forwards"]["value"] == workload()["nfe"]
    assert rows["dit_transfer_bytes"]["status"] == "unsupported"
    assert rows["dit_transfer_bytes"]["value"] is None and "入口" in display_reading(rows["dit_transfer_bytes"])
    assert rows["torch_peak_allocated_bytes"]["status"] == "not_measured"
    assert rows["fallback_calls"]["value"] == 2
    assert all(msg["anchor"] == sampling["anchor"] for msg in report["issues"])
    html = as_html({"<svg>": report})
    assert "#run-1-phase-2" in html and '<section id="run-1-phase-2">' in html
    assert "<script>" not in html and "<svg>" not in html and "&lt;script&gt;" in html
    assert report["unassigned_seconds"] == .5


def test_per_phase_peaks_differ_and_original_api_preserves_run_high_water():
    class StepsCuda(FakeCuda):
        pk = 0

        def reset_peak_memory_stats(self, device):
            super().reset_peak_memory_stats(device)
            self.pk = 10

        def max_memory_allocated(self, device):
            return self.pk

    clock, cuda = Clock(), StepsCuda()
    meter = SynchronizedCudaMeasurement(workload(), cache_state="warm", runtime_identity=identity(),
        exclusive_process=True, clock=clock, cuda_backend=cuda)
    meter.attach_diagnostics({})
    with meter.stage("sampling"):
        clock.value = 1
        cuda.pk = 900
    with meter.stage("video_vae"):
        clock.value = 3
        cuda.pk = 370
    result = meter.finish()
    rows = build_runtime_diagnostics(result)["phases"]
    peaks = [next(row["value"] for row in phase["readings"] if row["name"] == "torch_peak_allocated_bytes")
             for phase in rows]
    assert peaks == [900, 370]
    assert result["resource_observations"][-1]["torch_peak_allocated_bytes"] == 900
    assert cuda.calls.count(("reset", 0)) == 3


def test_failed_stage_does_not_mask_original_failure_or_become_complete():
    clock = Clock()
    meter = Measurement(workload(), cache_state="cold", clock=clock)
    meter.attach_diagnostics({})
    with pytest.raises(FileNotFoundError, match="missing-encoder"):
        with meter.stage("trim_and_delivery"):
            clock.value = 1
            raise FileNotFoundError("missing-encoder")
    receipt = meter.finish()
    report = build_runtime_diagnostics(receipt)
    assert report["status"] == "failed"
    assert report["issues"][0]["anchor"] == "phase-1"
    with pytest.raises(ValueError, match="cannot be reported"):
        build_runtime_diagnostics({**receipt, "status": "complete"})


@pytest.mark.parametrize("change", ["unit", "duplicate", "missing-phase", "invalid-total", "fake-zero", "invalid-role"])
def test_bad_diagnostic_evidence_is_not_interpreted_as_success(change):
    bas = _make()
    reading = bas["diagnostics"]["readings"][0]
    if change == "unit":
        reading["unit"] = "bytes"
    elif change == "duplicate":
        bas["diagnostics"]["readings"].append(dict(reading))
    elif change == "missing-phase":
        reading["phase_index"] = 99
    elif change == "invalid-total":
        bas["elapsed_seconds"] = 1
    elif change == "fake-zero":
        reading.update(status="not_measured", value=0, reason="unknown metrics")
    elif change == "invalid-role":
        reading["name"] = "untyped"
    with pytest.raises(ValueError):
        build_runtime_diagnostics(bas)


def test_stage_binding_cannot_reassociate_repeat_name_or_write_after_close():
    clock = Clock()
    meter = Measurement(workload(), cache_state="cold", clock=clock)
    with pytest.raises(RuntimeError, match="inside"):
        meter.record_diagnostic("dense_attention_calls", 0, source="probe")
    meter.attach_diagnostics({})
    for i in [1, 2]:
        with meter.stage("sampling"):
            meter.record_diagnostic("dense_attention_calls", i * 50, source="probe")
            clock.value = i
    report = build_runtime_diagnostics(meter.finish())
    assert [phase["anchor"] for phase in report["phases"]] == ["phase-1", "phase-2"]
    assert [phase["readings"][0]["value"] for phase in report["phases"]] == [50, 100]
    with pytest.raises(RuntimeError, match="closed"):
        meter.attach_diagnostics({})
    with pytest.raises(ValueError):
        DiagnosticCapture({"pretend_backend": "fastest"})


def _matrix():
    return {f"{keep}/{label}": _make(cold=label == "cold", retain=keep, cache=label != "warm-off")
            for keep in [True, False] for label in ["cold", "warm-off", "warm-on"]}


def test_full_matrix_explicit_miss_hits_and_all_links_resolve():
    data = build_runtime_matrix(_matrix())
    assert [x["conditioning_cache_hit"]["value"] for x in data["cold"]] == [False, False]
    assert [x["conditioning_cache_hit"]["value"] for x in data["warm"]] == [False, True, False, True]
    assert [x["dit_resident_before"]["value"] for x in data["warm"]] == [192, 192, 0, 0]
    assert data["speedup_claim"] is False
    ids, hrefs = set(), set()

    class Check(HTMLParser):
        def handle_starttag(self, tag, attrs):
            fields = dict(attrs)
            if "id" in fields:
                assert fields["id"] not in ids
                ids.add(fields["id"])
            if "href" in fields:
                hrefs.add(fields["href"])

    page = matrix_html(data)
    Check().feed(page)
    assert "matrix" in ids and all(link[0] == "#" and link[1:] in ids for link in hrefs)
    assert "不等于加速结论" in page


@pytest.mark.parametrize("mutation", ["different-workload", "cache-hit", "forwards-missing", "wrong-cache"])
def test_matrix_rejects_incomparable_cases(mutation):
    input_rows = _matrix()
    changed = deepcopy(input_rows["False/warm-on"])
    if mutation == "different-workload":
        changed["workload"]["seed"] += 1
    elif mutation == "cache-hit":
        changed["cache_hit"] = True
    elif mutation == "forwards-missing":
        changed["diagnostics"]["readings"] = [
            record for record in changed["diagnostics"]["readings"] if record["name"] != "actual_forwards"]
    elif mutation == "wrong-cache":
        changed["diagnostics"]["readings"][0]["value"] = False
    input_rows["False/warm-on"] = changed
    with pytest.raises(ValueError):
        build_runtime_matrix(input_rows)


def test_owned_attention_wrapper_delegates_existing_callable_and_restores(monkeypatch):
    from pathlib import Path
    from importlib import import_module

    tools = Path(__file__).resolve().parents[1] / "tools"
    monkeypatch.syspath_prepend(str(tools))
    probe = import_module("h3_runtime_matrix")
    ops = SimpleNamespace(scaled_dot_product_attention=lambda x: x + 1)
    def dispatch(x, preferred_attention=None, transformer_options=None):
        override = (transformer_options or {}).get("optimized_attention_override")
        return override(x) if override else ops.scaled_dot_product_attention(x)
    core = SimpleNamespace(optimized_attention=dispatch)
    with probe._counter_for_attention(core, ops) as (routes, calls):
        assert core.optimized_attention(7) == 8
        assert core.optimized_attention(7, transformer_options={"optimized_attention_override":lambda x:x+2}) == 9
        assert calls["dispatch"] == 2 and calls["dense"] == 1
        assert set(routes) == {"dispatch", "<lambda>"}
    assert core.optimized_attention is dispatch and ops.scaled_dot_product_attention(1) == 2
