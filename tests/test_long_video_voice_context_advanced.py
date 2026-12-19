from __future__ import annotations

import json

import pytest

from h3_audio_t8_pkg.long_video_voice_context_advanced import (
    build_long_video_voice_context_plan,
    release_long_video_voice_context_plan,
)


def _build(dialogue, *, policy="abstain", review=True):
    return build_long_video_voice_context_plan(
        "voice-test",
        226 / 24,
        124,
        22,
        "同一镜头，保持人物身份和环境声连续。",
        json.dumps(dialogue, ensure_ascii=False),
        json.dumps({"甲": 1, "B": 2}, ensure_ascii=False),
        policy,
        review,
    )


def test_multilingual_turns_compile_exact_tags_and_independent_pin_frames():
    result = _build(
        [
            {"speaker": "甲", "text": "你好。", "start_seconds": 0, "end_seconds": 1},
            {"speaker": "B", "text": "I am here!", "start_seconds": 6, "end_seconds": 7},
        ]
    )
    plan, prompt_json, pins_json, ready, review_required, report_json = result
    assert ready is True and review_required is True
    assert "<Audio 1>" in prompt_json and "<Audio 2>" in prompt_json
    pins = json.loads(pins_json)["audio_pin_frames"]
    assert pins[0]["render_local_start_frame"] == 0
    assert all(item["audio_injection"].startswith("reference_tag_only") for item in pins)
    assert plan["prompt_primary_audio_ordinal_required"] == 0
    assert json.loads(report_json)["turn_count"] == 2


def test_cross_boundary_long_sentence_abstains_without_silent_truncation():
    plan, prompt_json, _pins, ready, _review, report_json = _build(
        [{"speaker": "甲", "text": "这一句会跨越固定分段边界", "start_seconds": 4.5, "end_seconds": 5.5}]
    )
    assert ready is False
    assert plan["status"] == "abstain_cross_boundary_sentence"
    assert len(plan["cross_boundary_turns"]) == 1
    assert json.loads(report_json)["warnings"]
    assert "这一句" not in prompt_json


def test_experimental_duplicate_policy_preserves_exact_text_in_both_segments():
    plan, prompt_json, _pins, ready, _review, _report = _build(
        [{"speaker": "甲", "text": "连续长句", "start_seconds": 4.5, "end_seconds": 5.5}],
        policy="duplicate_exact_text_exp",
    )
    assert ready is True
    prompts = json.loads(prompt_json)["segments"]
    assert sum("连续长句" in item["prompt"] for item in prompts) == 2
    assert plan["adaptive_boundary_shift"] is False


def test_no_dialogue_is_valid_and_review_gate_is_hash_bound():
    plan, _prompts, _pins, ready, _review, _report = _build([])
    assert ready is True
    blocked = release_long_video_voice_context_plan(plan, False)
    assert blocked[0] == "" and blocked[2] is False
    released = release_long_video_voice_context_plan(plan, True)
    assert released[0] and released[2] is True
    plan["segments"][0]["prompt"] = "tampered"
    with pytest.raises(ValueError, match="hash"):
        release_long_video_voice_context_plan(plan, True)


@pytest.mark.parametrize("start, end", [
    (-0.01, 1), (9, 226 / 24 + 0.01), (False, 1), (0, True), (0, None), (0, 1e308),
])
def test_reject_bad_dialogue_times_before_frame_rounding(start, end):
    with pytest.raises(ValueError, match="dialogue turn 0"):
        _build([{"speaker": "B", "text": "Hello.", "start_seconds": start, "end_seconds": end}])


@pytest.mark.parametrize("bindings", [
    '{"B":true}', '{"B":2.75}', '{"B":null}', '{"B":1,"B":2}',
    '[{"speaker":"B","audio_ordinal":1.1}]',
])
def test_voice_bindings_do_not_silently_redirect_a_speaker(bindings):
    with pytest.raises(ValueError, match="ordinal|duplicate"):
        build_long_video_voice_context_plan(
            "voice-test", 8, 124, 22, "",
            '[{"speaker":"B","text":"Hello.","start_seconds":0,"end_seconds":1}]',
            bindings,
        )


@pytest.mark.parametrize("context", [5, 22, 39])
def test_exact_boundary_and_last_frame_pins_roundtrip_through_review(context):
    total = 124 + (124 - context) + 1
    turns = [
        {"speaker": "B", "text": "End.", "start_seconds": 123 / 24, "end_seconds": 124 / 24},
        {"speaker": "B", "text": "Next.", "start_seconds": 124 / 24, "end_seconds": 125 / 24},
        {"speaker": "B", "text": "Last.", "start_seconds": (total - 1) / 24, "end_seconds": total / 24},
    ]
    plan, _, pins, ready, _, _ = build_long_video_voice_context_plan(
        "voice-test", total / 24, 124, context, "", json.dumps(turns), '{"B":2}'
    )
    assert ready and not plan["cross_boundary_turns"]
    _, approved, released, _ = release_long_video_voice_context_plan(plan, True)
    assert released
    rows = json.loads(approved)["audio_pin_frames"]
    assert rows == json.loads(pins)["audio_pin_frames"]
    assert [(row["segment_index"], row["render_local_start_frame"], row["render_local_end_frame"])
            for row in rows] == [(0, 123, 124), (1, context, context + 1), (2, context, context + 1)]


@pytest.mark.parametrize("approval", ["false", "0", 1, None])
def test_review_gate_requires_explicit_boolean_approval(approval):
    plan = _build([])[0]
    with pytest.raises(ValueError, match="first_shot_approved"):
        release_long_video_voice_context_plan(plan, approval)


def test_review_gate_cannot_force_a_cross_boundary_turn_ready():
    plan = _build([{"speaker": "B", "text": "Wait!", "start_seconds": 5, "end_seconds": 6}])[0]
    prompts, pins, released, report = release_long_video_voice_context_plan(plan, True)
    assert (prompts, pins, released) == ("", "", False)
    assert json.loads(report)["status"] == "abstain_plan_not_ready"
    with pytest.raises(ValueError, match="first_shot_review_required"):
        _build([], review=None)
