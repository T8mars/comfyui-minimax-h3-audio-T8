from __future__ import annotations

import json

import pytest
import torch

from h3_audio_t8_pkg.timing import make_timing_plan, window_audio
from helpers import make_audio


def test_short_scene_gets_trained_minimum_context_without_timeline_drift():
    plan = make_timing_plan(0.0, 1.0, ensure_minimum_context=True, source_duration_seconds=1.0)
    assert plan.frame_count == 124
    assert plan.render_duration_seconds == pytest.approx(124 / 24)
    assert plan.final_duration_seconds == 1.0
    assert plan.main_prompt_start_seconds == pytest.approx(plan.final_trim_start_seconds)
    assert "main requested action starts" in plan.prompt_note()


def test_warmup_and_alignment_are_reflected_in_final_trim():
    plan = make_timing_plan(10.0, 2.0, 1.0, 1.0, True, 20.0)
    assert plan.frame_count == 124
    assert plan.final_trim_start_seconds == pytest.approx(1 + ((124 / 24) - 4) / 2)
    assert json.loads(plan.report())["frame_count"] == 124


def test_audio_window_slices_and_zero_pads_at_source_start():
    audio = make_audio(seconds=1.0, sample_rate=24000, value=0.5)
    plan = make_timing_plan(0.0, 1.0, ensure_minimum_context=True, source_duration_seconds=1.0)
    output = window_audio(audio, plan)
    assert output["waveform"].shape[-1] == round((124 / 24) * 24000)
    first_nonzero = int(torch.nonzero(output["waveform"][0, 0], as_tuple=False)[0])
    assert first_nonzero == round(plan.left_pad_seconds * 24000)


def test_invalid_scene_duration_fails():
    with pytest.raises(ValueError):
        make_timing_plan(0, 0)


@pytest.mark.parametrize("frame_count", [11, 23, 63, 95, 99, 111, 123])
def test_record_context_half_frame_rounds_even_independent_of_source_origin(frame_count):
    for origin in (0., .6, 12.125, 117.8, 86399.):
        plan = make_timing_plan(origin, frame_count / 24)
        assert plan.frame_count == 124
        assert round(plan.final_trim_start_seconds * 24) == round((124 - frame_count) / 2)


def test_one_real_fractional_tail_cannot_overrun_the_generated_canvas():
    import math
    duration = math.nextafter(124 / 24, math.inf)
    plan = make_timing_plan(.6, duration)
    assert math.ceil(duration * 24) <= plan.frame_count
    assert make_timing_plan(.6, 124 / 24).frame_count == 124
    assert make_timing_plan(10_000_000., 158 / 24).frame_count == 158


@pytest.mark.parametrize("field", ["scene_start_seconds", "scene_duration_seconds", "warmup_seconds",
                                   "cooldown_seconds", "source_duration_seconds"])
@pytest.mark.parametrize("invalid", [float("inf"), float("nan"), 10**400])
def test_invalid_clock_reports_a_value_error(field, invalid):
    args = dict(scene_start_seconds=0., scene_duration_seconds=1.)
    args[field] = invalid
    with pytest.raises(ValueError):
        make_timing_plan(**args)
