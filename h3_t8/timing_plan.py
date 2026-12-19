"""Pure timing contract shared by AudioWindow and the Director compiler."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math

from .frame_grid import FPS, MIN_TRAINED_FRAMES, align_frame_count


@dataclass(frozen=True)
class TimingPlan:
    frame_count: int
    render_duration_seconds: float
    source_slice_start_seconds: float
    source_slice_duration_seconds: float
    left_pad_seconds: float
    right_pad_seconds: float
    final_trim_start_seconds: float
    final_duration_seconds: float
    main_prompt_start_seconds: float
    main_prompt_end_seconds: float
    # Retain the caller's original float rather than reconstructing a half-
    # sample boundary through subtractive context/padding arithmetic. Optional
    # for callers that still construct a plan from the historical report keys.
    scene_start_seconds: float | None = None

    def report(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    def prompt_note(self) -> str:
        return (
            f"Timing: context starts at 0.00s; main requested action starts at "
            f"{self.main_prompt_start_seconds:.2f}s and ends at {self.main_prompt_end_seconds:.2f}s."
        )


def make_timing_plan(
    scene_start_seconds: float,
    scene_duration_seconds: float,
    warmup_seconds: float = 0.0,
    cooldown_seconds: float = 0.0,
    ensure_minimum_context: bool = True,
    source_duration_seconds: float = 0.0,
) -> TimingPlan:
    try:
        valid = all(not isinstance(value, bool) and math.isfinite(value) for value in (
            scene_start_seconds, scene_duration_seconds, warmup_seconds, cooldown_seconds, source_duration_seconds
        ))
    except (OverflowError, TypeError):
        valid = False
    if not valid:
        raise ValueError("Scene, context and source clocks must be finite numbers")
    if scene_start_seconds < 0:
        raise ValueError("scene_start_seconds cannot be negative")
    if scene_duration_seconds <= 0:
        raise ValueError("scene_duration_seconds must be positive")
    if warmup_seconds < 0 or cooldown_seconds < 0:
        raise ValueError("warmup_seconds and cooldown_seconds cannot be negative")

    # Work in frame units relative to the requested clip. Subtracting two
    # absolute timestamps made both the padded length and half-frame rounding
    # depend on the recording's start offset.
    visible = float(scene_duration_seconds) * FPS
    head = float(warmup_seconds) * FPS
    context = head + visible + float(cooldown_seconds) * FPS
    if not math.isfinite(context):
        raise ValueError("Requested duration cannot be represented in frames")
    required = max(context, MIN_TRAINED_FRAMES) if ensure_minimum_context else context
    trim_start = (head + (required - context) / 2) / FPS
    ideal_start = scene_start_seconds - trim_start
    # Keep the historical context tolerance, but the Director explicitly
    # delivers ceil(visible) frames and those must actually fit on the canvas.
    frame_count = align_frame_count(max(math.ceil(visible), math.ceil(required - 1e-9)))
    render_duration = frame_count / FPS
    # Grid alignment extends the tail, never shifts the user's requested scene.
    ideal_end = ideal_start + render_duration
    if not math.isfinite(ideal_end) or ideal_end <= ideal_start:
        raise ValueError("Source time range cannot be represented")
    slice_start = max(0.0, ideal_start)
    left_pad = max(0.0, -ideal_start)
    available_end = (
        source_duration_seconds if source_duration_seconds > 0 else ideal_end
    )
    slice_end = min(ideal_end, available_end)
    slice_duration = max(0.0, slice_end - slice_start)
    right_pad = max(0.0, render_duration - left_pad - slice_duration)

    return TimingPlan(
        frame_count=frame_count,
        render_duration_seconds=render_duration,
        source_slice_start_seconds=slice_start,
        source_slice_duration_seconds=slice_duration,
        left_pad_seconds=left_pad,
        right_pad_seconds=right_pad,
        final_trim_start_seconds=trim_start,
        final_duration_seconds=scene_duration_seconds,
        main_prompt_start_seconds=trim_start,
        main_prompt_end_seconds=trim_start + scene_duration_seconds,
        scene_start_seconds=scene_start_seconds,
    )
