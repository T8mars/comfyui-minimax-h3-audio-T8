from __future__ import annotations

import functools
import inspect
import json
import types

import pytest
import torch
from comfy.ldm.minimax import model as minimax_model

import h3_audio_t8_pkg.multikeyframe_advanced as multikeyframe_module

from h3_audio_t8_pkg.conditioning import (
    HYBRID_KEYFRAME_SENTINEL,
    HYBRID_LAYOUT_LEGACY_SENTINEL,
    assert_hybrid_layout_contract,
    build_conditioning,
    build_packed_layout,
)
from h3_audio_t8_pkg.long_video import patch_long_video_model
from h3_audio_t8_pkg.multikeyframe_advanced import (
    ACTUAL_FRAME_INDEX,
    MULTIKEYFRAME_SCHEMA,
    MULTIKEYFRAME_SCHEMA_KEY,
    PAYLOAD_VISUAL_NOISE_AUGS_KEY,
    VISUAL_NOISE_AUGS_KEY,
    _condition_rows_with_augs,
    _mask_row_values_compat,
    _segment_timestep_plan,
    _target_mask_timestep_rows,
    append_keyframe_plan,
    build_multikeyframe_conditioning,
    native_middle_keyframe_support,
    patch_multikeyframe_model,
    resolve_keyframe_plan,
)
from h3_audio_t8_pkg.nodes_multikeyframe_advanced import (
    MiniMaxH3KeyframePlanT8Advanced,
    MiniMaxH3MultiKeyframeConditioningT8Advanced,
)
from helpers import FakeAudioVAE, FakeClip, FakeVideoVAE, make_audio


def make_image(value=0.5, height=128, width=128):
    return torch.full((1, height, width, 3), value)


class _CondConstant:
    def __init__(self, cond):
        self.cond = cond


class _FakeModelPatcher:
    def __init__(self, model, object_patches=None):
        self.model = model
        self.object_patches = dict(object_patches or {})

    def clone(self):
        return _FakeModelPatcher(self.model, self.object_patches)

    def get_model_object(self, name):
        if name in self.object_patches:
            return self.object_patches[name]
        current = self.model
        for part in name.split("."):
            current = getattr(current, part)
        return current

    def add_object_patch(self, name, obj):
        self.object_patches[name] = obj


def make_model_patcher():
    diffusion_type = type("MiniMaxH3Model", (), {})
    diffusion = diffusion_type()
    diffusion.patch_size = (1, 2, 2)

    diffusion._forward = types.MethodType(
        minimax_model.MiniMaxH3Model._forward, diffusion
    )

    model_type = type("MiniMaxH3", (), {})
    base = model_type()
    base.diffusion_model = diffusion

    def extra_conds(_self, **kwargs):
        layout = build_packed_layout(
            7,
            37,
            8,
            8,
            207,
            keyframes=kwargs.get("minimax_keyframes"),
            refs=kwargs.get("minimax_refs"),
            frame_count=kwargs.get("minimax_frame_count"),
        )
        payload = {
            "layout": layout,
            "keyframes": kwargs.get("minimax_keyframes"),
            "refs": kwargs.get("minimax_refs"),
            "frame_count": kwargs.get("minimax_frame_count"),
        }
        return {"minimax_payload": _CondConstant(payload)}

    extra_conds.__module__ = "comfy.model_base"
    base.extra_conds = types.MethodType(extra_conds, base)
    return _FakeModelPatcher(base)


def test_advanced_node_ids_end_with_advanced_and_are_experimental():
    plan = MiniMaxH3KeyframePlanT8Advanced.define_schema()
    conditioning = MiniMaxH3MultiKeyframeConditioningT8Advanced.define_schema()
    assert plan.node_id.endswith("Advanced")
    assert conditioning.node_id.endswith("Advanced")
    assert plan.is_experimental is True
    assert conditioning.is_experimental is True
    assert plan.category == "T8/MiniMax H3/Conditioning/Experimental"
    assert conditioning.category == plan.category
    plan_inputs = {item.id: item for item in plan.inputs}
    conditioning_inputs = {item.id: item for item in conditioning.inputs}
    assert plan_inputs["visual_noise_aug"].default == 0.999
    assert "not a calibrated linear strength" in plan_inputs["visual_noise_aug"].tooltip
    for input_id in ("first_frame_noise_aug", "last_frame_noise_aug"):
        assert conditioning_inputs[input_id].default == 0.999
        assert "not a calibrated" in conditioning_inputs[input_id].tooltip
        assert "原始混噪值" in conditioning_inputs[input_id].display_name
    assert "shared" in conditioning_inputs["reference_visual_noise_aug"].tooltip


def test_plan_resolves_frame_seconds_and_percent_deterministically():
    plan = append_keyframe_plan(None, make_image(0.1), "frame", 31, 0.999, "center_crop", True)
    plan = append_keyframe_plan(plan, make_image(0.2), "seconds", 2.0, 0.995, "stretch", True)
    plan = append_keyframe_plan(plan, make_image(0.3), "percent", 75.0, 0.99, "center_crop", True)
    resolved = resolve_keyframe_plan(plan, 124)
    assert [item["frame_index"] for item in resolved] == [31, 48, 92]
    assert [item["visual_noise_aug"] for item in resolved] == [0.999, 0.995, 0.99]


@pytest.mark.parametrize(
    ("mode", "position", "match"),
    [
        ("frame", 0, "must be in 1..122"),
        ("frame", 123, "must be in 1..122"),
        ("frame", 2.5, "must be an integer"),
        ("seconds", -1, "must be non-negative"),
        ("percent", 101, "between 0 and 100"),
    ],
)
def test_plan_rejects_invalid_or_endpoint_positions(mode, position, match):
    plan = append_keyframe_plan(
        None, make_image(), mode, position, 0.999, "center_crop", True
    )
    with pytest.raises(ValueError, match=match):
        resolve_keyframe_plan(plan, 124)


def test_plan_rejects_two_entries_resolving_to_the_same_frame():
    plan = append_keyframe_plan(None, make_image(0.1), "frame", 48, 0.999, "center_crop", True)
    plan = append_keyframe_plan(plan, make_image(0.2), "seconds", 2.0, 0.995, "center_crop", True)
    with pytest.raises(ValueError, match="both resolve to frame 48"):
        resolve_keyframe_plan(plan, 124)


def _conditioning_args():
    return {
        "clip": FakeClip(),
        "video_vae": FakeVideoVAE(),
        "audio_vae": FakeAudioVAE(),
        "prompt": "A dancer follows the keyframe path",
        "width": 128,
        "height": 128,
        "length": 124,
        "task_type": "FL2VA",
        "audio_mode": "native",
        "audio_denoise_strength": 0.35,
        "add_source_as_reference": False,
        "prompt_primary_audio_ordinal": 0,
        "strict_prompt_tags": True,
        "ref_image_size": "match",
        "reference_video_policy": "official_2_to_15s",
        "drive_audio": None,
        "final_audio": None,
        "first_frame": make_image(0.1),
        "last_frame": make_image(0.9),
        "ref_images": None,
        "ref_videos": None,
        "ref_video_audios": None,
        "ref_audios": None,
    }


def test_empty_default_advanced_plan_is_the_exact_stable_fast_path():
    stable_args = _conditioning_args()
    stable = build_conditioning(**stable_args)

    advanced_args = _conditioning_args()
    marker_model = object()
    advanced = build_multikeyframe_conditioning(
        model=marker_model,
        keyframe_plan=None,
        first_frame_noise_aug=0.999,
        last_frame_noise_aug=0.999,
        reference_visual_noise_aug=0.999,
        **advanced_args,
    )
    assert advanced[0] is marker_model
    advanced_conditioning, advanced_latent = advanced[1], advanced[2]
    assert advanced_conditioning[0][1].keys() == stable[0][0][1].keys()
    assert MULTIKEYFRAME_SCHEMA_KEY not in advanced_conditioning[0][1]
    for actual, expected in zip(
        advanced_latent["samples"].unbind(), stable[1]["samples"].unbind()
    ):
        assert torch.equal(actual, expected)
    assert advanced[3:6] == stable[2:5]
    report = json.loads(advanced[-1])
    assert report["status"] == "stable_fast_path"
    assert report["model_cloned"] is False
    assert report["stable_conditioning_report"] == stable[5]


def test_advanced_build_adds_sorted_middle_keyframes_and_independent_augs():
    plan = append_keyframe_plan(None, make_image(0.4), "percent", 75, 0.98, "center_crop", True)
    plan = append_keyframe_plan(plan, make_image(0.3), "frame", 31, 0.995, "stretch", True)
    model = make_model_patcher()
    args = _conditioning_args()
    result = build_multikeyframe_conditioning(
        model=model,
        keyframe_plan=plan,
        first_frame_noise_aug=0.999,
        last_frame_noise_aug=0.99,
        reference_visual_noise_aug=0.999,
        **args,
    )
    patched_model, positive = result[0], result[1]
    metadata = positive[0][1]
    assert patched_model is not model
    assert "extra_conds" in patched_model.object_patches
    assert "diffusion_model._forward" in patched_model.object_patches
    assert [item[ACTUAL_FRAME_INDEX] for item in metadata["minimax_keyframes"]] == [
        0,
        31,
        92,
        123,
    ]
    assert [item["resolved_frame_index"] for item in metadata["minimax_keyframes"]] == [
        0,
        31,
        92,
        123,
    ]
    assert metadata[VISUAL_NOISE_AUGS_KEY] == [0.999, 0.995, 0.98, 0.99]
    token_kwargs = args["clip"].tokenize_calls[0][1]
    assert len(token_kwargs["images"]) == 4
    keyframe_map = json.loads(result[-2])
    assert [item["frame_index"] for item in keyframe_map] == [0, 31, 92, 123]
    report = json.loads(result[-1])
    assert report["middle_keyframe_count"] == 2
    assert report["per_condition_forward_patch"] is True
    assert report["memory_safety_tier"] == "unproven_experimental"
    assert report["recommended_default_visual_noise_aug"] == 0.999
    assert "not a VRAM percentage" in report["added_rows_estimate_scope"]
    assert any("not a VRAM percentage" in warning for warning in report["warnings"])


def test_advanced_positive_miswire_uses_native_layout_or_legacy_fails_closed():
    plan = append_keyframe_plan(
        None, make_image(0.4), "frame", 31, 0.999, "center_crop", True
    )
    model = make_model_patcher()
    result = build_multikeyframe_conditioning(
        model=model,
        keyframe_plan=plan,
        first_frame_noise_aug=0.999,
        last_frame_noise_aug=0.999,
        reference_visual_noise_aug=0.999,
        **_conditioning_args(),
    )
    metadata = result[1][0][1]
    if native_middle_keyframe_support():
        payload = model.model.extra_conds(**metadata)["minimax_payload"].cond
        cond_starts = [
            start
            for start, _stop, kind in payload["layout"].segments
            if kind == "cond"
        ]
        actual = [
            float(payload["layout"].position_ids[start, 0]) for start in cond_starts
        ]
        assert actual == pytest.approx(
            [7.0, 7.0 + 5 / 3 * 31, 7.0 + 5 / 3 * 123]
        )
    else:
        with pytest.raises(ValueError, match="only first/last keyframe anchors are supported"):
            model.model.extra_conds(**metadata)


def test_reference_only_advanced_use_is_rejected_before_model_execution():
    args = _conditioning_args()
    args.update(
        {
            "first_frame": None,
            "last_frame": None,
            "task_type": "auto",
            "ref_images": {"ref_image_1": make_image(0.5)},
        }
    )
    with pytest.raises(ValueError, match="only supports FL2VA"):
        build_multikeyframe_conditioning(
            model=make_model_patcher(),
            keyframe_plan=None,
            first_frame_noise_aug=0.999,
            last_frame_noise_aug=0.999,
            reference_visual_noise_aug=0.98,
            **args,
        )


def test_hybrid_payload_preserves_visual_and_audio_reference_order():
    plan = append_keyframe_plan(
        None, make_image(0.4), "frame", 31, 0.999, "center_crop", True
    )
    args = _conditioning_args()
    args.update(
        {
            "task_type": "Hybrid",
            "drive_audio": make_audio(5),
            "audio_mode": "reference_only",
            "add_source_as_reference": True,
            "ref_images": {"ref_image_1": make_image(0.6)},
            "ref_videos": {"ref_video_1": torch.zeros((48, 64, 64, 3))},
            "ref_video_audios": {"ref_video_audio_1": make_audio(2)},
            "ref_audios": {"ref_audio_1": make_audio(1)},
        }
    )
    model = make_model_patcher()
    result = build_multikeyframe_conditioning(
        model=model,
        keyframe_plan=plan,
        first_frame_noise_aug=0.999,
        last_frame_noise_aug=0.999,
        reference_visual_noise_aug=0.999,
        **args,
    )
    metadata = result[1][0][1]
    refs = metadata["minimax_refs"]
    if assert_hybrid_layout_contract() == HYBRID_LAYOUT_LEGACY_SENTINEL:
        assert [ref["kind"] for ref in refs] == [
            HYBRID_KEYFRAME_SENTINEL,
            HYBRID_KEYFRAME_SENTINEL,
            HYBRID_KEYFRAME_SENTINEL,
            "image",
            "video_audio",
            "audio",
            "audio",
        ]
    else:
        assert [ref["kind"] for ref in refs] == [
            "image", "video_audio", "audio", "audio"
        ]
    payload = result[0].object_patches["extra_conds"](**metadata)["minimax_payload"].cond
    assert len(payload["cond_video_latents"]) == 5
    assert len(payload["cond_audio_latents"]) == 3
    assert payload[PAYLOAD_VISUAL_NOISE_AUGS_KEY] == [0.999] * 5


def test_scoped_extra_conds_patch_repairs_positions_and_payload_order():
    keyframes = [
        {
            "resolved_frame_index": 0,
            ACTUAL_FRAME_INDEX: frame,
            "latent": torch.full((1, 24, 1, 8, 8), float(index)),
        }
        for index, frame in enumerate([0, 31, 92, 123])
    ]
    model = make_model_patcher()
    patched = patch_multikeyframe_model(model, require_per_condition_forward=True)
    out = patched.object_patches["extra_conds"](
        **{
            MULTIKEYFRAME_SCHEMA_KEY: MULTIKEYFRAME_SCHEMA,
            "minimax_keyframes": keyframes,
            "minimax_frame_count": 124,
            VISUAL_NOISE_AUGS_KEY: [0.999, 0.995, 0.98, 0.99],
        }
    )
    payload = out["minimax_payload"].cond
    layout = payload["layout"]
    cond_segments = [(a, b) for a, b, kind in layout.segments if kind == "cond"]
    actual_times = [float(layout.position_ids[start, 0]) for start, _ in cond_segments]
    assert actual_times == pytest.approx(
        [7.0, 7.0 + 5 / 3 * 31, 7.0 + 5 / 3 * 92, 7.0 + 5 / 3 * 123]
    )
    assert payload[PAYLOAD_VISUAL_NOISE_AUGS_KEY] == [0.999, 0.995, 0.98, 0.99]
    assert len(payload["cond_video_latents"]) == 4
    assert "extra_conds" not in model.object_patches


def test_equivalent_core_source_text_change_does_not_disable_multikeyframe(
    monkeypatch,
):
    native_getsource = multikeyframe_module.inspect.getsource
    baseline_support = native_middle_keyframe_support()

    def equivalent_source(value):
        return native_getsource(value) + "\n# equivalent source-only change\n"

    monkeypatch.setattr(multikeyframe_module.inspect, "getsource", equivalent_source)
    assert native_middle_keyframe_support() is baseline_support
    patched = patch_multikeyframe_model(
        make_model_patcher(), require_per_condition_forward=True
    )
    assert "diffusion_model._forward" in patched.object_patches


def test_per_condition_rows_and_timesteps_change_only_the_selected_condition():
    fake_model = types.SimpleNamespace(patch_size=(1, 2, 2))
    latents = [
        torch.full((1, 24, 1, 4, 4), 0.25),
        torch.full((1, 24, 1, 4, 4), 0.75),
    ]
    payload_a = {
        "cond_video_latents": latents,
        PAYLOAD_VISUAL_NOISE_AUGS_KEY: [0.999, 0.95],
        "seed": 123,
    }
    payload_b = {
        "cond_video_latents": latents,
        PAYLOAD_VISUAL_NOISE_AUGS_KEY: [0.98, 0.95],
        "seed": 123,
    }
    rows_a = _condition_rows_with_augs(fake_model, payload_a, torch.device("cpu"))
    rows_b = _condition_rows_with_augs(fake_model, payload_b, torch.device("cpu"))
    rows_per_condition = rows_a.shape[0] // 2
    assert not torch.equal(rows_a[:rows_per_condition], rows_b[:rows_per_condition])
    assert torch.equal(rows_a[rows_per_condition:], rows_b[rows_per_condition:])

    keyframes = [
        {"resolved_frame_index": 0, "latent": latents[0]},
        {"resolved_frame_index": 4, "latent": latents[1]},
    ]
    layout = build_packed_layout(
        7, 2, 4, 4, 8, keyframes=keyframes, frame_count=5
    )
    times = _segment_timestep_plan(layout, 0.1, 0.2, [0.999, 0.95], 1.0)
    cond_times = [
        times[index]
        for index, (_a, _b, kind) in enumerate(layout.segments)
        if kind == "cond"
    ]
    assert cond_times == [0.999, 0.95]


def test_current_core_target_mask_rows_are_preserved_by_advanced_forward():
    sigma_video = torch.tensor(0.5)
    video_mask = torch.tensor(
        [[[[[1.0, 1.0, 0.5, 0.5], [1.0, 1.0, 0.5, 0.5],
             [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]]]]]
    ).reshape(1, 1, 1, 4, 4)
    audio_mask = torch.tensor([[[[1.0, 0.5], [0.0, 1.0]]]])
    video_time, audio_time, video_rows, audio_rows = _target_mask_timestep_rows(
        video_mask,
        audio_mask,
        sigma_video,
        0.5,
        0.25,
        1,
        4,
        4,
    )
    expected_video_mask = _mask_row_values_compat(video_mask[0, 0], 1, 4, 4)
    expected_video_rows = (1.0 - expected_video_mask * sigma_video).clamp(
        max=max(0.5, minimax_model.VISUAL_COND_TIMESTEP)
    )
    expected_audio_rows = (1.0 - audio_mask[0, 0].reshape(-1) * 0.75).clamp(
        max=max(0.25, minimax_model.AUDIO_COND_TIMESTEP)
    )
    assert video_time == 0.5
    assert audio_time == 0.25
    assert torch.equal(video_rows, expected_video_rows)
    assert torch.equal(audio_rows, expected_audio_rows)


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("curve", [False, True])
def test_installed_forward_runs_real_core_with_keyframes_and_independent_strengths(monkeypatch, masked, curve):
    import comfy.ops
    from comfy.ldm.modules import attention
    monkeypatch.setattr(minimax_model, "optimized_attention", attention.attention_pytorch)
    torch.manual_seed(443)
    diffusion = minimax_model.MiniMaxH3Model(
        hidden_size=8, num_layers=1, token_refiner_num_layers=0,
        num_attention_heads=2, attention_head_dim=8, ffn_hidden_size=16,
        text_dim=8, timestep_input_dim=4, time_embed_hidden_size=8, time_embed_dim=4,
        rope_inv_freq_len=1, adaln_curve_grid=8 if curve else None,
        dtype=torch.float32, device="cpu", operations=comfy.ops.disable_weight_init)
    for parameter in diffusion.parameters():
        torch.nn.init.normal_(parameter, std=0.05)
    diffusion.requires_grad_(False)
    diffusion.rope.inv_freq.fill_(1.)
    if curve:
        diffusion.adaln_t_table.normal_(std=0.1)
    patcher = make_model_patcher()
    patcher.model.diffusion_model = diffusion
    patched = patch_multikeyframe_model(patcher, require_per_condition_forward=True)
    installed = patched.get_model_object("diffusion_model._forward")
    assert installed.__func__ is not diffusion._forward.__func__
    latents = [torch.randn(1, 24, 1, 4, 4) for _ in range(2)]
    keyframes = [{"resolved_frame_index": index * 4, "latent": latent}
                 for index, latent in enumerate(latents)]
    layout = minimax_model.PackedLayout(2, 2, 4, 4, 3, keyframes=keyframes)
    payload = {"layout": layout, "cond_video_latents": latents, "keyframes": keyframes,
               "visual_cond_noise_aug": 0.999, PAYLOAD_VISUAL_NOISE_AUGS_KEY: [0.999, 0.999],
               MULTIKEYFRAME_SCHEMA_KEY: MULTIKEYFRAME_SCHEMA, "seed": 99}
    x = [torch.randn(1, 24, 2, 4, 4), torch.randn(1, 32, 2, 3)]
    context, timestep = torch.randn(1, 2, 8), torch.tensor([500.])
    masks = {}
    if masked:
        masks["denoise_mask"] = torch.ones(1, 1, 2, 4, 4)
        masks["denoise_mask"][:, :, 0] = 0.
        masks["audio_denoise_mask"] = torch.tensor([[[[0., .5, 1.], [0., .5, 1.]]]])
    options = {"sample_sigmas": torch.tensor([1., .5, 0.])}
    block_dispatch = []
    native_run_blocks = getattr(diffusion, "_run_blocks", None)
    if native_run_blocks is not None:
        def observe_native_blocks(*args, **kwargs):
            block_dispatch.append(True)
            return native_run_blocks(*args, **kwargs)
        monkeypatch.setattr(diffusion, "_run_blocks", observe_native_blocks)
    with torch.no_grad():
        expected = diffusion._forward(x, timestep, context, transformer_options=options.copy(),
                                      minimax_payload=payload, **masks)
        actual = installed(x, timestep, context, transformer_options=options.copy(),
                           minimax_payload=payload, **masks)
        for left, right in zip(expected, actual):
            torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-6)
        changed = dict(payload, **{PAYLOAD_VISUAL_NOISE_AUGS_KEY: [0.7, 0.999]})
        revised = installed(x, timestep, context, transformer_options=options.copy(),
                            minimax_payload=changed, **masks)
        assert not torch.equal(actual[0], revised[0])
        for left, right in zip(actual, revised):
            assert left.shape == right.shape and torch.isfinite(right).all()
    if native_run_blocks is not None:
        # One dispatch for the direct reference and each of the two patched
        # calls; the custom path must not bypass Core's current block helper.
        assert len(block_dispatch) == 3
    assert payload[PAYLOAD_VISUAL_NOISE_AUGS_KEY] == [0.999, 0.999]
    assert patcher.object_patches == {}  # original model was not modified
    assert not torch.cuda.is_initialized()


def test_conditioning_report_does_not_claim_retained_foreign_forward_is_active():
    model = make_model_patcher()
    selected = types.MethodType(lambda self, *args, **kwargs: "foreign", model.model.diffusion_model)
    model.add_object_patch("diffusion_model._forward", selected)
    result = build_multikeyframe_conditioning(
        model=model, first_frame_noise_aug=.9, last_frame_noise_aug=.99, **_conditioning_args())
    report = json.loads(result[-1])
    assert report["per_condition_forward_requested"] is True
    assert report["per_condition_forward_patch"] is False
    assert any("requested but is not installed" in warning for warning in report["warnings"])
    assert result[0].get_model_object("diffusion_model._forward") is selected


def test_fully_generated_target_masks_keep_the_unmasked_schedule():
    video_time, audio_time, video_rows, audio_rows = _target_mask_timestep_rows(
        torch.ones((1, 1, 1, 4, 4)),
        torch.ones((1, 1, 2, 3)),
        torch.tensor(0.5),
        0.5,
        0.25,
        1,
        4,
        4,
    )
    assert video_time == 0.5
    assert audio_time == 0.25
    assert video_rows is None
    assert audio_rows is None


def test_uniform_default_condition_rows_match_current_comfyui_core_exactly():
    fake_model = types.SimpleNamespace(patch_size=(1, 2, 2))
    payload = {
        "cond_video_latents": [torch.rand((1, 24, 1, 4, 4)) for _ in range(2)],
        PAYLOAD_VISUAL_NOISE_AUGS_KEY: [0.999, 0.999],
        "visual_cond_noise_aug": 0.999,
        "seed": 987,
    }
    actual = _condition_rows_with_augs(fake_model, payload, torch.device("cpu"))
    expected = minimax_model.MiniMaxH3Model._cond_video_rows(
        fake_model, payload, torch.device("cpu")
    )
    assert torch.equal(actual, expected)


def test_middle_keyframes_require_both_stable_endpoints():
    plan = append_keyframe_plan(None, make_image(), "frame", 31, 0.999, "center_crop", True)
    args = _conditioning_args()
    args["last_frame"] = None
    args["task_type"] = "auto"
    with pytest.raises(ValueError, match="require both first_frame and last_frame"):
        build_multikeyframe_conditioning(
            model=make_model_patcher(), keyframe_plan=plan, **args
        )


def test_advanced_patch_keeps_long_video_extra_conds_with_advisory(caplog):
    model = make_model_patcher()
    original = model.get_model_object("extra_conds")
    original.__func__._t8_long_video_patch_version = 1
    try:
        patched = patch_multikeyframe_model(model, require_per_condition_forward=False)
        assert callable(patched.get_model_object('extra_conds'))
        assert model.get_model_object('extra_conds').__func__ is original.__func__
        assert 'continuing' in caplog.text
    finally:
        del original.__func__._t8_long_video_patch_version


def test_long_video_keeps_advanced_extra_conds_in_reverse_order(caplog):
    advanced = patch_multikeyframe_model(
        make_model_patcher(), require_per_condition_forward=False
    )
    chosen = advanced.get_model_object('extra_conds')
    patched = patch_long_video_model(advanced)
    assert callable(patched.get_model_object('extra_conds'))
    assert advanced.get_model_object('extra_conds') is chosen
    assert 'continuing' in caplog.text


def test_different_advanced_extra_conds_version_is_retained_unverified(caplog):
    model = make_model_patcher()
    original = model.get_model_object("extra_conds")
    original.__func__._t8_multikeyframe_patch_version = 999
    try:
        patched = patch_multikeyframe_model(model, require_per_condition_forward=False)
        assert patched.get_model_object('extra_conds').__func__ is original.__func__
        assert 'continuing' in caplog.text
    finally:
        del original.__func__._t8_multikeyframe_patch_version


def test_foreign_forward_without_source_markers_is_retained_and_executes():
    model = make_model_patcher()
    calls = []
    def forward(self, *args, **kwargs):
        calls.append(kwargs['minimax_payload'])
        return 'selected-forward'
    selected = types.MethodType(forward, model.model.diffusion_model)
    model.add_object_patch('diffusion_model._forward', selected)
    patched = patch_multikeyframe_model(model, require_per_condition_forward=True)
    payload = {MULTIKEYFRAME_SCHEMA_KEY: MULTIKEYFRAME_SCHEMA}
    assert patched.get_model_object('diffusion_model._forward') is selected
    assert patched.get_model_object('diffusion_model._forward')(minimax_payload=payload) == 'selected-forward'
    assert calls == [payload] and model.get_model_object('diffusion_model._forward') is selected


def test_semantically_compatible_process_global_packed_layout_wrapper_is_accepted(
    monkeypatch,
):
    original = minimax_model.PackedLayout.__init__
    baseline_support = native_middle_keyframe_support()

    @functools.wraps(original)
    def wrapped(self, *args, **kwargs):
        return original(self, *args, **kwargs)

    monkeypatch.setattr(minimax_model.PackedLayout, "__init__", wrapped)
    assert native_middle_keyframe_support() is baseline_support


def test_verified_obsolete_painter_layout_patch_is_bypassed_for_multikeyframe(
    monkeypatch,
):
    original = minimax_model.PackedLayout.__init__
    baseline_support = native_middle_keyframe_support()

    def obsolete_painter_wrapper(
        self,
        text_len,
        latent_t,
        latent_h,
        latent_w,
        audio_t,
        keyframes=None,
        refs=None,
        frame_count=None,
    ):
        return original(
            self,
            text_len,
            latent_t,
            latent_h,
            latent_w,
            audio_t,
            keyframes=keyframes,
            refs=refs,
            frame_count=frame_count,
        )

    obsolete_painter_wrapper._minimax_kfref_layout_patched = True
    monkeypatch.setattr(
        minimax_model.PackedLayout, "__init__", obsolete_painter_wrapper
    )
    assert native_middle_keyframe_support() is baseline_support
    # A wrapper passing frame_count is obsolete only when Core removed it.
    expected = original if "frame_count" not in inspect.signature(original).parameters else obsolete_painter_wrapper
    assert minimax_model.PackedLayout.__init__ is expected
