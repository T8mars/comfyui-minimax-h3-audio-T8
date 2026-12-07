from hashlib import sha256
import json

import av
import numpy as np
import pytest
import torch
from comfy.nested_tensor import NestedTensor

from h3_audio_t8_pkg.h3_t8 import nodes_blocking_cues as nodes
from h3_audio_t8_pkg.h3_t8.blocking_cues import (
    conditioning_parts, final_audio_for_blocking, prepare_blocking, render_audio_cues,
    render_silhouettes, verify_blocking,
)
from h3_audio_t8_pkg.h3_t8.trajectory_control_advanced import build_trajectory_control_plan


EVENTS = [
    {"target": "B", "frame": 8, "text": "Dip its head", "cue": "chime", "duration_frames": 2},
    {"target": "A", "frame": 5, "text": "Raise its left hand", "cue": "tap"},
    {"target": "B", "frame": 5, "cue": "chime"},
]


def fixture(**changes):
    plan, *_ = build_trajectory_control_plan(keyframes_json=json.dumps([
        {"object_id": "B", "frame": 0, "x": .70, "y": .20, "w": .23, "h": .55},
        {"object_id": "B", "frame": 21, "x": .09, "y": .20, "w": .23, "h": .55},
        {"object_id": "A", "frame": 0, "x": .09, "y": .20, "w": .23, "h": .55},
        {"object_id": "A", "frame": 21, "x": .70, "y": .20, "w": .23, "h": .55},
    ]), width=64, height=32, length=22, fps=24., easing="linear", clip_policy="reject_outside")
    pic_a = torch.full((1, 14, 8, 3), .75)
    pic_b = torch.full((1, 9, 13, 3), .5)
    matte_a, matte_b = (torch.zeros_like(img[..., 0]) for img in (pic_a, pic_b))
    matte_a[:, 1:13, 2:7] = 1
    matte_b[:, 1:8, 3:10] = 1
    args = dict(trajectory_plan=plan, target_a_id="A", target_b_id="B", target_a_image=pic_a, target_b_image=pic_b,
                target_a_matte=matte_a, target_b_matte=matte_b, beats_json=json.dumps(EVENTS))
    args.update(changes)
    return prepare_blocking(**args)


def test_role_order_shaped_silhouettes_and_exact_frame_clock():
    plan = fixture()
    trajectory, beat = verify_blocking(plan)
    assert [(v["target"], v["frame"]) for v in beat] == [("A", 5), ("B", 5), ("B", 8)]
    media = render_silhouettes(plan, trajectory)
    assert media.shape == (22, 32, 64, 3)
    assert media[0, 14, 13, 0] > .8 and media[0, 14, 50, 1] > .7
    assert media[-1, 14, 13, 1] > .7 and media[-1, 14, 50, 0] > .8
    assert torch.all(media[:, 0, 0] == .12)
    assert torch.all(plan.pictures[0][0, 0, 0] == .2)
    assert torch.all(plan.pictures[0][0, 4, 4] == .75)
    cue, events = render_audio_cues(plan.ids, beat, 22)
    assert cue["sample_rate"] == 48000 and cue["waveform"].shape == (1, 2, 44000)
    assert [(v["channel"], v["start_sample"], v["stop_sample"]) for v in events] == [
        (0, 10000, 12000), (1, 10000, 12000), (1, 16000, 20000)]
    for channel, on, off in ((0, 10000, 12000), (1, 16000, 20000)):
        assert cue["waveform"][0, channel, on - 1] == 0
        assert cue["waveform"][0, channel, on] > 0
        assert cue["waveform"][0, channel, off] == 0


@pytest.mark.parametrize("removed", [0, 1, 2])
def test_ablation_removes_only_one_control_never_removes_cast(removed):
    plan = fixture()
    full = conditioning_parts(plan, "Wide stage.", True, True, True)
    flags = [True, True, True]
    flags[removed] = False
    out = conditioning_parts(plan, "Wide stage.", *flags)
    assert all(out[0][k] is full[0][k] for k in full[0])
    assert (out[1] is None) == (removed == 0) and (out[2] is None) == (removed == 1)
    assert ("A (Picture 1): Raise" in out[3]) == (removed != 2)
    assert ("B (Picture 2): Dip" in out[3]) == (removed != 2)
    assert ("<Video 1>" in out[3]) == (removed != 0)
    if removed == 1:
        assert out[3] == full[3]  # isolate native audio, not a prompt rewrite
    assert out[4].condition_sha256 != full[4].condition_sha256
    if removed != 0:
        assert torch.equal(out[1]["ref_video_0"], full[1]["ref_video_0"])
    if removed != 1:
        assert torch.equal(out[2]["waveform"], full[2]["waveform"])


@pytest.mark.parametrize("events", [
    [{"target": "C", "frame": 3, "text": "turn"}],
    [{"target": "A", "frame": True, "text": "turn"}],
    [{"target": "A", "frame": 21, "cue": "tap", "duration_frames": 2}],
    [{"target": "A", "frame": 0, "cue": "tap", "duration_frames": 4}, {"target": "A", "frame": 3, "cue": "tap"}],
    [{"target": "A", "frame": 3, "text": "turn"}, {"target": "A", "frame": 3, "cue": "tap"}],
])
def test_incorrect_subject_clock_and_same_channel_overlap_are_rejected(events):
    with pytest.raises(ValueError):
        fixture(beats_json=json.dumps(events))


def test_signed_plan_detects_tamper_and_deliver_rejects_the_diagnostic_cue_even_if_disabled():
    plan = fixture()
    parts = conditioning_parts(plan, "Wide stage.", False, False, False)
    cue, _ = render_audio_cues(plan.ids, verify_blocking(plan)[1], 22)
    with pytest.raises(ValueError, match="not an original soundtrack"):
        final_audio_for_blocking(parts[4], cue)
    changed = cue["waveform"].clone()[..., :-1]
    with pytest.raises(ValueError, match="full source timeline"):
        final_audio_for_blocking(parts[4], dict(sample_rate=48000, waveform=changed))
    plan.mattes[0][0, 0, 0] = .9
    with pytest.raises(ValueError, match="content changed"):
        verify_blocking(plan)


def test_condition_uses_native_frame_zero_audio_guide_and_does_not_set_mux(monkeypatch):
    plan = fixture()
    calls = []
    def mock_condition(*args, **kwargs):
        calls.append((args[3], kwargs))
        return "positive", {}, None, args[3], None, "observed"

    def mock_append(positive, latent, index, **kwargs):
        assert index == 0 and positive == "positive" and kwargs["image"] is None
        assert kwargs["audio"]["waveform"].shape == (1, 2, 44000)
        calls.append("native-audio-only")
        return "with audio", '{"audio_encoded": true, "resolved_frame_index": 0}'

    monkeypatch.setattr(nodes, "build_conditioning", mock_condition)
    monkeypatch.setattr(nodes, "append_branch_guide", mock_append)
    out = nodes.MiniMaxH3BlockingCueConditionT8.execute(plan, object(), object(), object(), "Scene").result
    assert out[0] == "with audio" and len(calls) == 2 and calls[1] == "native-audio-only"
    assert "ref_audios" not in calls[0][1] and "drive_audio" not in calls[0][1] and "final_audio" not in calls[0][1]
    assert out[1][nodes.LATENT_BINDING] == out[2].condition_sha256
    assert not json.loads(out[-1])["original_track_consumed_by_model"]


def test_real_audio_master_is_original_only_even_when_audio_cue_and_generated_audio_are_nonzero(tmp_path, monkeypatch):
    plan = fixture()
    _, _, cue, _, binding, _ = conditioning_parts(plan, "Scene", True, True, True)
    original = dict(sample_rate=48000, waveform=torch.linspace(-.08, .08, 88000).reshape(1, 2, -1))
    created = dict(samples=NestedTensor((torch.zeros(1, 24, 7, 2, 4), torch.fill(torch.empty(1, 32, 2, 38), 0.515))),
                   t8_blocking_condition_sha256=binding.condition_sha256)
    class DecodeVideo:
        def decode(self, pixels):
            assert pixels.ndim == 5
            return torch.zeros(1, 22, 32, 64, 3) + .11

    monkeypatch.setattr(nodes.folder_paths, "get_output_directory", lambda: str(tmp_path))
    out = nodes.MiniMaxH3BlockingCueDeliveryT8.execute(binding, created, DecodeVideo(), "safe", original).result
    report = json.loads(out[-1])
    assert report["sampler_retained_condition_marker"]
    assert report["guide_audio_used"] is report["generated_audio_used"] is False
    expected = np.ascontiguousarray(original["waveform"][0].T.numpy(), dtype="<f4").tobytes()
    assert report["master"]["decoded_pcm"]["sha256"] == sha256(expected).hexdigest()
    with av.open(out[1]) as c:
        samples = np.concatenate([f.to_ndarray().reshape(-1, 2) for f in c.decode(audio=0)]).tobytes()
    assert samples == expected and samples != cue["waveform"].numpy().tobytes()
    with pytest.raises(ValueError, match="different blocking condition"):
        nodes.MiniMaxH3BlockingCueDeliveryT8.execute(
            binding, {**created, nodes.LATENT_BINDING: "wrong"}, DecodeVideo(), "invalid", original)
