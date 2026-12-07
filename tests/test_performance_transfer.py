import json
from fractions import Fraction
from hashlib import sha256

import av
import numpy as np
import pytest
import torch
from comfy.nested_tensor import NestedTensor

from h3_audio_t8_pkg.h3_t8 import nodes_performance_transfer as nodes
from h3_audio_t8_pkg.h3_t8.performance_delivery import deliver_performance
from h3_audio_t8_pkg.h3_t8.performance_transfer import (assemble_performance, finish_performance_shot,
    performance_shot, prepare_performance, shot_dialogue, shot_reference_inputs)


def case(mode="replace_performer", **overrides):
    source = (torch.arange(7, dtype=torch.float32) / 8)[:, None, None, None].expand(7, 32, 32, 3).clone()
    motion = 1 - source
    target = torch.zeros_like(source[:1]) + 0.75
    waveform = torch.linspace(-.71, .71, 2*14000, dtype=torch.float32).reshape(1, 2, 14000)
    args = dict(source=source, motion=motion, target=target, cuts_json="[3]", mode=mode, guide_kind="pose",
                source_audio={"waveform": waveform, "sample_rate": 48000})
    if mode == "replace_performer":
        alpha = torch.zeros_like(source[..., 0])
        alpha[:, :, 4:10] = .5
        alpha[:, :, 10:16] = 1
        protect = torch.zeros_like(alpha)
        protect[:, :, 12] = 1
        args.update(replace_alpha=alpha, protect=protect)
    else:
        args["actor"] = torch.full_like(target, .875)
    args.update(overrides)
    return prepare_performance(**args)


def takes(plan):
    first, second = [performance_shot(plan, i) for i in range(2)]
    sample0 = torch.full((5, 32, 32, 3), 1., dtype=torch.float32)
    sample1 = torch.full_like(sample0, 0.875)
    # Named unmistakable padding, which must never reach the hard cut or output.
    sample0[3:] = 0.2
    sample1[4:] = 0.2
    return [finish_performance_shot(first, sample0), finish_performance_shot(second, sample1)]


def test_replace_owns_pixels_including_companion_and_never_feeds_original_actor():
    plan = case()
    original = plan.source.clone()
    shot = performance_shot(plan, 0)
    imgs, clips = shot_reference_inputs(shot)
    assert list(imgs) == ["ref_image_0"] and list(clips) == ["ref_video_0", "ref_video_1"]
    source_ref, pose = clips.values()
    assert torch.all(source_ref[..., 4:12, :] == .5)
    assert torch.equal(source_ref[2, :, 12], original[2, :, 12])
    assert torch.equal(source_ref[2], source_ref[-1]) and torch.equal(pose[2], pose[-1])
    assert not torch.equal(source_ref[-1], original[3])
    frames, track, report = assemble_performance(plan, takes(plan))
    assert torch.equal(frames[plan.alpha == 0], original[plan.alpha == 0])
    assert torch.equal(plan.source, original)
    assert (frames[2, 0, 5, 0].item(), frames[2, 0, 12, 0].item()) == (0.625, 0.25)
    assert (frames[2, 0, 13, 0].item(), frames[3, 0, 13, 0].item()) == (1, 0.875)
    assert track is plan.source_audio and report["cuts"] == [3]
    assert report["source_rgb_background_retained"]


def test_rescene_keeps_references_separate_and_hard_cut_no_old_pixel_copy():
    plan = case("replace_setting")
    pic, clip = shot_reference_inputs(performance_shot(plan, 1))
    assert pic["ref_image_0"] is plan.target and pic["ref_image_1"] is plan.actor
    assert list(clip) == ["ref_video_0"]
    assert torch.equal(clip["ref_video_0"][:4], plan.motion[3:])
    assert torch.equal(clip["ref_video_0"][-1], plan.motion[-1])
    frames, audio, report = assemble_performance(plan, takes(plan))
    assert (torch.all(frames[:3] == 1) and torch.all(frames[3:] == 0.875))
    assert audio is plan.source_audio and not report["source_rgb_background_retained"]
    assert report["native_frames"] == 7 and not report["reviewed_pose_lip_or_identity"]


@pytest.mark.parametrize("cuts", ["{}", "[0]", "[7]", "[3,2]", "[2,2]", "[true]", "[2.5]"])
def test_bad_cut_rejected(cuts):
    with pytest.raises(ValueError, match="Hard cuts"):
        case(cuts_json=cuts)


def test_wrong_protection_clock_and_duplicate_or_mixed_takes_are_rejected():
    with pytest.raises(ValueError, match="frame.*mask|one mask per source frame"):
        case(replace_alpha=torch.ones(1, 32, 32))
    with pytest.raises(ValueError, match="full source timeline"):
        case(source_audio={"waveform": torch.zeros(1, 2, 4000), "sample_rate": 48000})
    with pytest.raises(ValueError, match="does not preserve"):
        case("replace_setting", replace_alpha=torch.ones(7, 32, 32))
    with pytest.raises(ValueError, match="24-fps"):
        case(fps=25)
    plan = case()
    left, right = takes(plan)
    for invalid in ([left, left], [right, left], [left], [left, takes(case())[1]]):
        with pytest.raises(ValueError, match="same plan per cut"):
            assemble_performance(plan, invalid)
    with pytest.raises(ValueError, match="matching RGB"):
        finish_performance_shot(left.shot, torch.ones(6, 32, 32, 3))


@pytest.mark.parametrize("mode", ["replace_performer", "replace_setting"])
def test_finish_unwraps_native_video_vae_singleton_without_folding_batches_or_shortening(mode):
    plan = case(mode)
    shot = performance_shot(plan, 0)
    raw = torch.full((1, 5, 32, 32, 3), .8)
    raw[:, 3:] = .2
    video = torch.zeros((1, 24, 2, 2, 2))
    audio = torch.zeros((1, 32, 2, 16))

    class NativeVideoVAE:
        def decode(self, value):
            assert value is video
            return raw

    take, images = nodes.MiniMaxH3PerformanceFinishT8.execute(
        shot, {"samples": NestedTensor((video, audio))}, NativeVideoVAE()).result
    assert take.shot is shot and images.shape == (3, 32, 32, 3)
    assert torch.equal(images, finish_performance_shot(shot, raw[0]).frames)
    for wrong in (raw.expand(2, -1, -1, -1, -1), raw[:, :-1], raw[:, :, :-1]):
        with pytest.raises(ValueError, match="matching RGB IMAGE: expected"):
            finish_performance_shot(shot, wrong)


def test_dialogue_rounds_adjacent_ranges_once_no_bgm_or_first_frame(monkeypatch):
    plan = case("replace_setting")
    rate = 44100
    track = {"sample_rate": rate, "waveform": torch.zeros(1, 1, round(Fraction(rate*7, 24)))}
    track["waveform"][0, 0, 1] = -1
    s0, s1 = (shot_dialogue(performance_shot(plan, i), track) for i in range(2))
    assert torch.equal(torch.cat([s0["waveform"], s1["waveform"]], dim=-1), track["waveform"])
    observed = {}
    def conditioner(*args, **kwargs):
        observed.update(kwargs)
        return "conditioning", "latent", None, None, None, "native observation"

    monkeypatch.setattr(nodes, "build_conditioning", conditioner)
    def guide(positive, latent, index, **kwargs):
        assert (positive, latent, index) == ("conditioning", "latent", 2)
        assert kwargs["image"].shape[0] == 1
        return "edited_conditioning", '{"real_contract":"external"}'

    monkeypatch.setattr(nodes, "append_branch_guide", guide)
    condition = nodes.MiniMaxH3PerformanceConditionT8
    out = condition.execute(plan, 1, object(), object(), object(), "ordinary prompt", dialogue=track,
                            midframe=plan.target, midframe_index=2).result
    assert out[0] == "edited_conditioning" and observed["audio_mode"] == "lock_source"
    assert torch.equal(observed["drive_audio"]["waveform"], s1["waveform"])
    assert list(observed["ref_videos"]) == ["ref_video_0"] and "first_frame" not in observed
    assert not json.loads(out[3])["original_audio_used_for_conditioning"]
    with pytest.raises(ValueError, match="shot-local"):
        condition.execute(plan, 1, None, None, None, "", midframe=plan.target, midframe_index=4)


def test_real_ffv1_and_original_pcm_delivery_reads_back_cut_and_protected_pixels(tmp_path):
    plan = case()
    rendered = takes(plan)
    folder, report = deliver_performance(plan, rendered, tmp_path, "delivery")
    expected, audio, _ = assemble_performance(plan, rendered)
    with av.open(str(folder / "master.mkv")) as container:
        frames = np.stack([f.to_ndarray(format="rgb24") for f in container.decode(video=0)])
    assert np.array_equal(frames, (expected * 255).round().to(torch.uint8).numpy())
    pcm = np.ascontiguousarray(audio["waveform"][0].T.numpy(), dtype="<f4")
    with av.open(str(folder / "master.mkv")) as container:
        seen = np.concatenate([f.to_ndarray().reshape(-1, 2) for f in container.decode(audio=0)])
    assert seen.tobytes() == pcm.tobytes()
    assert report["master"]["decoded_pcm"]["sha256"] == sha256(pcm).hexdigest()
    assert report["protected_pixels"] > 0
    assert (folder / "review.mp4").exists()
