import json
from functools import partial

import pytest
import torch

from h3_audio_t8_pkg import latent_spatial_geometry as spatial
from h3_audio_t8_pkg import latent_upscale_2d as two_d
from h3_audio_t8_pkg import learned_latent_upscale_advanced as three_d
from h3_audio_t8_pkg.nodes_latent_spatial_geometry import (
    MiniMaxH3SpatialControlT8,
    MiniMaxH3SpatialPass2ConditioningT8,
)
from test_latent_upscale_2d import entry, tiny_network
from test_learned_latent_upscale_advanced import _patch_model_manager, _ResizeNetwork


def test_pad_reports_exact_shared_coordinates_and_different_outside_mask_policy():
    v = torch.ones((1, 24, 3, 3, 7))
    region = torch.ones((1, 3, 7))
    latent = {"samples": v, "noise_mask": region}
    prepared, plan = spatial.attach_plan(latent, 224, 128, "pad", anchor_y=1)
    assert plan["source_yxhw"] == [0, 0, 3, 7]
    assert plan["content_yxhw"] == [2, 0, 6, 14]
    fake_upscaled = spatial.finish(
        prepared,
        spatial.transform(v, plan),
        None,
        plan,
        spatial.transform_mask(region, plan)[0],
    )
    im = torch.ones((1, 48, 112, 3))
    pixel_mask = torch.ones((1, 48, 112))
    control, mask, report = MiniMaxH3SpatialControlT8.execute(
        fake_upscaled, im, pixel_mask
    ).result
    assert control.shape == (1, 128, 224, 3)
    assert mask.shape == (1, 128, 224)
    assert (
        torch.count_nonzero(control[:, :32]) == torch.count_nonzero(mask[:, :32]) == 0
    )
    assert torch.all(control[:, 32:] == 1) and torch.all(mask[:, 32:] == 1)
    assert torch.all(fake_upscaled["noise_mask"] == 1)
    assert json.loads(report)["geometry"] == plan
    assert spatial.PLAN not in latent and spatial.PLAN not in fake_upscaled


@pytest.mark.parametrize(
    ("mode", "expected_source_rect", "expected_markers"),
    [
        ("crop", [0, 4, 5, 5], [4.0, 8.0]),
        ("resize", [0, 0, 5, 9], [0.0, 8.0]),
    ],
)
def test_odd_source_crop_and_nonuniform_resize_do_not_shift_origin(
    mode, expected_source_rect, expected_markers
):
    plan = spatial.make_plan((5, 9), (10, 10), mode, 1.0, 0.0)
    assert plan["source_yxhw"] == expected_source_rect
    ramp = torch.arange(9, dtype=torch.float32).reshape(1, 9).expand(5, 9)
    out = spatial.transform(ramp, plan)
    torch.testing.assert_close(out[0, [0, -1]], torch.tensor(expected_markers))
    assert out.shape == (10, 10)


def test_endpoint_and_canvas_reference_use_same_pixels_without_moving_other_references():
    base = torch.arange(21.0).reshape(1, 1, 1, 3, 7)
    source, plan = spatial.attach_plan({"samples": base}, 224, 128, "pad", anchor_y=1)
    new = spatial.transform(base, plan)
    result = spatial.finish(source, new, None, plan, None)
    soundtrack = torch.zeros((1, 32, 2, 11))
    portrait = torch.ones((1, 1, 1, 9, 5))
    metadata = {
        "minimax_keyframes": [
            {"resolved_frame_index": 0, "latent": base},
            {"resolved_frame_index": 55, "latent": base, "audio_latent": soundtrack},
        ],
        "minimax_refs": [
            {"kind": "image", "latent_h": 9, "latent_w": 5, "latent": portrait}
        ],
        "timing": object(),
        "minimax_frame_count": 56,
    }
    raw = [[torch.ones(1), metadata]]
    projected, report = MiniMaxH3SpatialPass2ConditioningT8.execute(result, raw).result
    out = projected[0][1]
    assert all(torch.equal(kf["latent"], new) for kf in out["minimax_keyframes"])
    assert [kf["resolved_frame_index"] for kf in out["minimax_keyframes"]] == [0, 55]
    assert out["minimax_keyframes"][1]["audio_latent"] is soundtrack
    assert (
        out["minimax_refs"][0]["latent"] is portrait
        and out["timing"] is metadata["timing"]
    )
    assert json.loads(report)["independent_references"] == 1
    assert spatial.ensure_conditioning(projected, plan) is projected
    assert spatial.APPLIED not in metadata
    with pytest.raises(ValueError, match="重复变换"):
        spatial.conditioning_for_plan(projected, plan)
    with pytest.raises(ValueError, match="没有统一"):
        spatial.ensure_conditioning([projected[0], raw[0]], plan)
    canvas_reference = {
        "kind": "video_audio",
        "latent_h": 3,
        "latent_w": 7,
        "latent": base,
        "audio_latent": soundtrack,
        "ref_audio_t": 11,
    }
    mapped, counts = spatial.conditioning_for_plan(
        [[torch.ones(1), {"minimax_refs": [canvas_reference]}]], plan, canvas_refs=True
    )
    ref = mapped[0][1]["minimax_refs"][0]
    assert counts["canvas_references"] == 1 and [ref["latent_h"], ref["latent_w"]] == [
        8,
        14,
    ]
    assert (
        torch.equal(ref["latent"], new)
        and ref["audio_latent"] is soundtrack
        and ref["ref_audio_t"] == 11
    )
    with pytest.raises(ValueError, match="不属于"):
        spatial.conditioning_for_plan(raw, plan, canvas_refs=True)


@pytest.mark.parametrize("backend", ["2d", "3d"])
@pytest.mark.parametrize("joint", [False, True])
def test_upscaler_and_reconcile_keep_video_only_and_joint_contract(
    monkeypatch, backend, joint
):
    if backend == "2d":
        entry(monkeypatch, tiny_network())
        upscale = partial(
            two_d.upscale_2d, model_name="fixture", precision="fp32", chunk_frames=2
        )
    else:
        _patch_model_manager(monkeypatch, _ResizeNetwork())
        upscale = partial(
            three_d.learned_upscale_h3_av_latent,
            model_name="fixture",
            size_mode="target_dimensions",
            scale_by=2,
            target_megapixels=0.45,
            target_width=224,
            target_height=128,
            aspect_policy="preserve_source",
            max_anisotropy=1.05,
            precision="fp16",
            release_policy="offload_after",
        )
    torch.manual_seed(51)
    video = torch.randn((1, 24, 7, 3, 7))
    audio = torch.randn((1, 32, 2, 40)) if joint else None
    mask = torch.zeros((1, 1, 7, 3, 7))
    mask[..., 1, 1:5] = 0.5
    audio_mask = torch.full_like(audio, 0.21) if joint else None
    plain = {
        "samples": spatial.repack(video, audio),
        "noise_mask": spatial.repack(mask, audio_mask),
    }
    source, plan = spatial.attach_plan(plain, 224, 128, "pad", anchor_y=1)
    out, w, h, raw_report = upscale(source)
    actual, actual_audio = spatial.video_audio(out["samples"])
    assert actual_audio is audio and actual.shape == (1, 24, 7, 8, 14)
    assert (w, h) == (224, 128) and spatial.applied(out) == plan
    assert not torch.count_nonzero(actual[..., :2, :])
    vm, am = tuple(out["noise_mask"].unbind()) if joint else (out["noise_mask"], None)
    assert am is audio_mask and torch.equal(vm, spatial.transform_mask(mask, plan)[0])
    report = json.loads(raw_report)
    assert report["video_only"] is (not joint)
    if backend == "2d":
        assert report["actual_network_calls"] == 4
    high = {
        "samples": spatial.repack(
            torch.zeros_like(actual), None if not joint else torch.zeros_like(audio)
        )
    }
    rejoined, _, raw = three_d.reconcile_two_pass_h3_latent(
        out,
        high,
        [],
        "first_pass",
        second_pass_audio_source="first_pass",
        second_pass_audio_strength=0.41,
    )
    assert spatial.applied(rejoined) == plan
    joined_v, joined_a = spatial.video_audio(rejoined["samples"])
    assert joined_v is actual and joined_a is audio
    if joint:
        vm2, am2 = rejoined["noise_mask"].unbind()
        assert vm2 is vm and torch.all(am2 == 0.41)
        assert json.loads(raw)["second_pass_video_mask_source"] == "planned_first_pass"
    else:
        assert rejoined["noise_mask"] is vm and json.loads(raw)["audio_source"] is None
    mixed = {
        "samples": spatial.repack(
            torch.zeros_like(actual), None if joint else torch.zeros((1, 32, 2, 40))
        )
    }
    with pytest.raises(ValueError, match="不会偷偷增减音轨"):
        three_d.reconcile_two_pass_h3_latent(out, mixed, [], "auto")


def test_rejects_corrupted_plans_wrong_grids_and_lost_receipts():
    v = torch.zeros((1, 24, 2, 5, 9))
    source, plan = spatial.attach_plan({"samples": v}, 160, 160, "crop")
    with pytest.raises(ValueError, match="32"):
        spatial.attach_plan({"samples": v}, 161, 160, "crop")
    with pytest.raises(ValueError, match="已改变"):
        spatial.checked({**plan, "content_yxhw": [1, 1, 8, 8]})
    with pytest.raises(ValueError, match="不一致"):
        spatial.pending(source, v[..., :4, :])
    with pytest.raises(ValueError, match="实际网格不符"):
        spatial.applied({"samples": v, spatial.APPLIED: plan})
    with pytest.raises(ValueError, match="不属于"):
        spatial.transform_mask(torch.ones((1, 4, 4)), plan)


@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("conflict", ["conditioning", "template", "pending"])
def test_reconcile_cannot_mix_same_grid_different_crop_anchors(joint, conflict):
    video = torch.randn(1, 24, 3, 6, 6)
    audio = torch.randn(1, 32, 2, 9) if joint else None
    left = spatial.make_plan((3, 7), (6, 6), "crop", anchor_x=0)
    right = spatial.make_plan((3, 7), (6, 6), "crop", anchor_x=1)
    data = {"samples": spatial.repack(video, audio), spatial.APPLIED: left}
    template = {"samples": spatial.repack(torch.zeros_like(video), audio)}
    source = [[torch.zeros(1), {"minimax_keyframes": [{"latent": torch.randn(1, 24, 1, 3, 7)}]}]]
    matched, _ = spatial.conditioning_for_plan(source, left)
    joined, _, _ = three_d.reconcile_two_pass_h3_latent(data, template, matched, "auto")
    assert spatial.applied(joined) == left
    if conflict == "conditioning":
        matched, _ = spatial.conditioning_for_plan(source, right)
    elif conflict == "template":
        template[spatial.APPLIED] = right
    else:
        data, _ = spatial.attach_plan(data, 96, 96, "resize")
    with pytest.raises(ValueError, match="空间计划"):
        three_d.reconcile_two_pass_h3_latent(data, template, matched, "auto")


def test_conditioning_receipt_does_not_override_actual_endpoint_shape():
    plan = spatial.make_plan((3, 7), (6, 6), "crop")
    stale = [[torch.zeros(1), {spatial.APPLIED: plan["sha256"],
                               "minimax_keyframes": [{"latent": torch.randn(1, 24, 1, 3, 7)}]}]]
    with pytest.raises(ValueError, match="keyframe"):
        spatial.ensure_conditioning(stale, plan)


@pytest.mark.parametrize("mask_source", ["template", "planned"])
@pytest.mark.parametrize("fault", ["nonfinite", "foreign", "time", "empty"])
def test_video_only_reconcile_validates_the_selected_mask(mask_source, fault):
    video = torch.ones(1, 24, 3, 6, 6)
    data = {"samples": video, spatial.APPLIED: spatial.make_plan((3, 7), (6, 6), "crop")}
    template = {"samples": torch.zeros_like(video)}
    owner = template if mask_source == "template" else data
    owner["noise_mask"] = torch.ones(1, 6, 6)
    result, _, _ = three_d.reconcile_two_pass_h3_latent(data, template, [], "auto")
    assert result["noise_mask"] is owner["noise_mask"]
    owner["noise_mask"] = {
        "nonfinite": torch.full((1, 6, 6), torch.nan),
        "foreign": spatial.repack(video, torch.ones(1, 32, 2, 9)),
        "time": torch.ones(1, 1, 5, 6, 6),
        "empty": torch.ones(0, 6, 6),
    }[fault]
    with pytest.raises(ValueError, match="noise_mask"):
        three_d.reconcile_two_pass_h3_latent(data, template, [], "auto")


@pytest.mark.parametrize("backend", ["2d", "3d"])
@pytest.mark.parametrize("stream", ["video", "audio"])
@pytest.mark.parametrize("scale", [1., 2.])
def test_learned_resize_rejects_nonfinite_masks_even_on_noop(monkeypatch, backend, stream, scale):
    v = torch.zeros(1, 24, 3, 4, 6)
    a = torch.zeros(1, 32, 2, 9)
    vm, am = torch.ones_like(v), torch.ones_like(a)
    (vm if stream == "video" else am).view(-1)[0] = torch.nan
    data = {"samples": spatial.repack(v, a), "noise_mask": spatial.repack(vm, am)}
    if backend == "2d":
        entry(monkeypatch, tiny_network())
        run = partial(two_d.upscale_2d, data, "fixture", precision="fp32", scale_by=scale)
    else:
        _patch_model_manager(monkeypatch, _ResizeNetwork())
        run = partial(
            three_d.learned_upscale_h3_av_latent, data, "fixture", "scale_by", scale,
            .6, 192, 128, "preserve_source", 1.05, "fp32", "offload_after",
        )
    with pytest.raises(ValueError, match="noise_mask"):
        run()
