import sys

import pytest
import torch
from test_acceleration_measurement import measured
from h3_audio_t8_pkg.acceleration_evidence import CallEvidence, assess_repeats, compare_av, compare_tensor


def test_latents_strict_hash_noncontiguous_and_zero_rows():
    ref = torch.tensor([[1., 0., 2.], [3., 0., 8.]], dtype=torch.bfloat16).T
    assert compare_tensor(ref, ref.contiguous(), chunk_elements=2)["bit_exact"]
    converted = compare_tensor(ref, ref.float())
    assert not converted["bit_exact"] and converted["max_abs"] == 0
    alt = ref.clone()
    alt[1, 1] = 1
    result = compare_tensor(ref, alt, chunk_elements=2)
    assert result["worst_row"] == 1 and result["worst_row_cosine"] == 0
    assert compare_tensor(ref * 0, ref)["relative_l2"] is None
    assert not compare_tensor(torch.tensor(0.), torch.tensor(-0.))["bit_exact"]


def test_audio_must_not_be_hidden_by_good_video():
    ref = dict(video=torch.randn(3, 4, 5), audio=torch.ones(8))
    alt = dict(ref, audio=ref["audio"] * .9)
    assert not compare_av(ref, alt)["numeric_pass"]
    bound = {"max_abs": .2, "relative_l2": .2, "min_cosine": .99}
    result = compare_av(ref, alt, tolerances=dict(video=bound, audio=bound))
    assert result["numeric_pass"] and not result["quality_accepted"]
    with pytest.raises(ValueError):
        compare_av(ref, {"video": ref["video"]})
    with pytest.raises(ValueError):
        compare_av(ref, alt, tolerances=dict(audio=bound))
    with pytest.raises(ValueError):
        compare_av(ref, dict(ref, audio=torch.full((8,), float("nan"))))
    with pytest.raises(ValueError):
        compare_tensor(ref["audio"], torch.zeros(1, 8))


def test_repeated_measurements_exclude_stale_caches_and_high_variance():
    base, alt = [measured() for _ in range(3)], [measured(9.4) for _ in range(3)]
    assert assess_repeats(base, alt)["meets_time_target"]
    assert not assess_repeats(base, alt, approximate=True)["meets_time_target"]
    alt[-1] = measured(11.)
    assert not assess_repeats(base, alt)["meets_time_target"]
    alt[-1]["experiment"] = {"heads": 2}
    with pytest.raises(ValueError, match="Mixed"):
        assess_repeats(base, alt)
    alt[-1]["cache_hit"] = True
    with pytest.raises(ValueError):
        assess_repeats(base, alt)


@pytest.mark.skipif(not hasattr(sys, "monitoring"), reason="isolated Python 3.12 driver")
def test_scoped_monitor_never_patches_model_or_leaks_into_next_call():
    class Layer:
        def forward(self):
            return NotImplemented

    layer, other = Layer(), Layer()
    monitor = CallEvidence()
    monitor.watch(layer.forward, "qkv", owner=layer)
    monitor.watch(layer.forward, "attempt", event="return")
    start = [sys.monitoring.get_tool(i) for i in range(6)]
    with pytest.raises(ArithmeticError):
        with monitor.capture():
            layer.forward()
            other.forward()
            raise ArithmeticError()
    assert start == [sys.monitoring.get_tool(i) for i in range(6)]
    layer.forward()
    assert monitor.counts == {"qkv": 1, "attempt:delegated": 2}


@pytest.mark.skipif(not hasattr(sys, "monitoring"), reason="3.12+ dispatch trace")
def test_eligibility_is_not_an_execution_counter():
    def eligible(ok):
        return ok
    def reason(tokens):
        return "below threshold" if tokens < 4 else None
    monitor = CallEvidence()
    monitor.watch(eligible, "routing.eligible", event="return", explain=True)
    monitor.watch(reason, "routing.dense_reason", event="return", explain=True)
    with monitor.capture():
        for n in (2, 4, 8):
            eligible(reason(n) is None)
    assert monitor.counts["routing.eligible:ineligible"] == 1
    assert monitor.counts["routing.eligible"] == 2
    assert monitor.counts["routing.dense_reason:below threshold"] == 1
    assert not any(k.startswith("attention.") for k in monitor.counts)
