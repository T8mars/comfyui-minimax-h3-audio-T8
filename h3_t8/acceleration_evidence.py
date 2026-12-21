"""Opt-in A/V comparisons for isolated H3 runs. A numerical pass is not visual approval."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import hashlib
import math
import statistics
import sys

from .acceleration_measurement import compare_equal_workload, summarize_repeated_measurements


def compare_tensor(reference, candidate, *, chunk_elements=262144):
    """Reduce on CPU in bounded pieces. Rows are the final axis; a silent row is not dropped."""
    import torch

    if reference.shape != candidate.shape or reference.numel() == 0:
        raise ValueError("Both tensors must have the same nonempty geometry")
    if not all(x.is_floating_point() and x.layout == torch.strided for x in (reference, candidate)):
        raise ValueError("Expected real, dense floating point tensors")
    if type(chunk_elements) is not int or chunk_elements < 1:
        raise ValueError("chunk_elements must be positive")
    width = reference.shape[-1] if reference.ndim else 1
    rows = max(1, chunk_elements // width)
    sums = [0., 0., 0., 0.]
    maximum, worst, worst_row = 0., 1., 0
    hashes = [hashlib.sha256(), hashlib.sha256()]
    a, b = [v.detach().reshape(-1, width) for v in (reference, candidate)]
    for start in range(0, a.shape[0], rows):
        pair = []
        for value, digest in zip((a, b), hashes):
            x = value[start:start + rows].cpu().contiguous()
            if not bool(torch.isfinite(x).all()):
                raise ValueError("Nonfinite latent at or after row " + str(start))
            digest.update(x.view(torch.uint8).numpy())
            pair.append(x.double())
        x, y = pair
        diff = x - y
        maximum = max(maximum, float(diff.abs().max()))
        xx, yy, xy, dd = ((z * t).sum(1) for z, t in ((x, x), (y, y), (x, y), (diff, diff)))
        for i, term in enumerate((xx, yy, xy, dd)):
            sums[i] += float(term.sum())
        denom = xx.sqrt() * yy.sqrt()
        cos = torch.where(denom > 0, xy / denom, (xx == yy).double()).clamp(-1, 1)
        low, index = cos.min(0)
        if float(low) < worst:
            worst, worst_row = float(low), start + int(index)
    aa, bb, ab, err = sums
    if not all(map(math.isfinite, sums)):
        raise ValueError("Overflow comparing latents")
    denom = math.sqrt(aa) * math.sqrt(bb)
    return dict(shape=list(reference.shape),
                reference_dtype=str(reference.dtype), candidate_dtype=str(candidate.dtype),
                sha256=[h.hexdigest() for h in hashes],
                bit_exact=reference.dtype == candidate.dtype and hashes[0].digest() == hashes[1].digest(),
                max_abs=maximum, rmse=math.sqrt(err / reference.numel()),
                relative_l2=math.sqrt(err / aa) if aa else (0. if not err else None),
                cosine=max(-1., min(1., ab / denom)) if denom else float(aa == bb),
                worst_row_cosine=worst, worst_row=worst_row)


def compare_av(reference, candidate, *, tolerances=None):
    """No borrowed universal tolerance for approximate models; explicit bounds for both streams."""
    streams = {"audio", "video"}
    if set(reference) != streams or set(candidate) != streams:
        raise ValueError("Require both video and audio latents")
    if tolerances is not None and set(tolerances) != streams:
        raise ValueError("Set bounds for both video and audio")
    result = {}
    for stream in sorted(streams):
        info = compare_tensor(reference[stream], candidate[stream])
        passed = info["bit_exact"]
        if tolerances is not None:
            bounds = tolerances[stream]
            if (not isinstance(bounds, dict) or set(bounds) != {"max_abs", "relative_l2", "min_cosine"}
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in bounds.values())
                    or min(bounds["max_abs"], bounds["relative_l2"]) < 0
                    or not -1 <= bounds["min_cosine"] <= 1):
                raise ValueError("Invalid per-stream bounds")
            passed = (info["max_abs"] <= bounds["max_abs"] and info["relative_l2"] is not None
                      and info["relative_l2"] <= bounds["relative_l2"]
                      and info["cosine"] >= bounds["min_cosine"])
        result[stream] = dict(info, within_bounds=passed)
    return dict(streams=result, mode="exact" if tolerances is None else "explicit_bounds",
                numeric_pass=all(x["within_bounds"] for x in result.values()), quality_accepted=False)


def assess_repeats(baseline, candidate, *, approximate=False):
    """Only compare like-for-like measurements; never make a review decision from timing."""
    a, b = list(baseline), list(candidate)
    if len(a) != len(b):
        raise ValueError("Unbalanced benchmark arms")
    sa, sb = [summarize_repeated_measurements(group) for group in (a, b)]
    for group in (a, b):
        def experiment(r):
            e = r.get("experiment", {})
            return tuple(e.get(k) for k in ("rows", "heads", "ffn", "memory_forward", "one_cast", "reuse_producer_cast",
                                             "requested_attention", "reference_refresh",
                                             "forecast", "speed_policy", "sigma", "arm"))
        if any(experiment(r) != experiment(group[0]) for r in group[1:]):
            raise ValueError("Mixed experiment settings within benchmark arm")
    for left, right in zip(a, b):
        compare_equal_workload(left, right)
    if [s["name"] for s in sa["stages"]] != [s["name"] for s in sb["stages"]]:
        raise ValueError("Cannot compare different stage sequences")
    base = sa["median_seconds"]
    gain = (base - sb["median_seconds"]) / base
    noise = max(s["max_seconds"] - s["min_seconds"] for s in (sa, sb)) / base

    def peak(items):
        peaks = [max((row["torch_peak_allocated_bytes"] for row in r["resource_observations"]
                      if "torch_peak_allocated_bytes" in row), default=None) for r in items]
        return statistics.median(peaks) if all(p is not None for p in peaks) else None

    pa, pb = peak(a), peak(b)
    saving = (pa - pb) / pa if pa and pb is not None else None
    return dict(baseline=sa, candidate=sb, median_seconds_saved_fraction=gain,
                allocator_saving_fraction=saving, timing_spread_fraction=noise,
                meets_time_target=gain >= (.10 if approximate else .05) and gain > noise,
                meets_allocator_target=saving is not None and saving >= .10,
                quality_accepted=False, scope="paired_timing_and_torch_allocations_only")


class CallEvidence:
    """Observe selected Python entries/returns without replacing a single model method.

    For a dedicated one-thread driver on Python 3.12+. Not a GPU kernel counter.
    Filters are by object identity, even when different layers share the same code.
    """
    def __init__(self):
        self.counts = Counter()
        self._rules = {}
        self._explain = set()
        self._owners = []
        self.active = False

    def watch(self, fn, name, *, owner=None, event="start", explain=False):
        code = getattr(fn, "__code__", None)
        if code is not None:
            self._rules.setdefault((event, code), {})[id(owner) if owner is not None else None] = name
            if owner is not None:
                self._owners.append(owner)
            if explain:
                self._explain.add(name)

    @contextmanager
    def capture(self):
        api = getattr(sys, "monitoring", None)
        if api is None or self.active:
            raise RuntimeError("Call evidence needs an exclusive Python 3.12+ worker")
        slot = next((i for i in (3, 4) if api.get_tool(i) is None), None)
        if slot is None:
            raise RuntimeError("No free local monitoring slot")
        api.use_tool_id(slot, "t8-benchmark")
        self.active = True
        events = {"start": api.events.PY_START, "return": api.events.PY_RETURN}
        masks = {}

        def record(code, offset, *args):
            event = "return" if args else "start"
            rules = self._rules.get((event, code), {})
            name = rules.get(None)
            if name is None and rules:
                frame = sys._getframe(1)
                name = rules.get(id(frame.f_locals.get("self")))
            if name:
                if event == "return" and name in self._explain:
                    value = args[0]
                    if value is False:
                        name += ":ineligible"
                    elif type(value) is str:
                        name += ":" + value[:96]
                if event == "return" and args[0] is NotImplemented:
                    name += ":delegated"
                self.counts[name] += 1
        try:
            for ev in events.values():
                api.register_callback(slot, ev, record)
            for event, code in self._rules:
                masks[code] = masks.get(code, 0) | events[event]
            for code, mask in masks.items():
                api.set_local_events(slot, code, mask)
            yield self
        finally:
            for code in masks:
                api.set_local_events(slot, code, 0)
            for ev in events.values():
                api.register_callback(slot, ev, None)
            api.free_tool_id(slot)
            self.active = False
