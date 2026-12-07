import asyncio
import json
from types import SimpleNamespace

import comfy.nested_tensor
import comfy.samplers
import comfy.utils
import pytest
import torch
from comfy_extras.nodes_custom_sampler import BasicGuider

import h3_audio_t8_pkg
from h3_audio_t8_pkg.nodes_prompt_edit_guidance import (
    MiniMaxH3PromptEditGuiderT8,
    MiniMaxH3PromptEditScopeT8,
)
from h3_audio_t8_pkg.prompt_edit_guidance import PromptEditGuider
from h3_audio_t8_pkg.prompt_edit_scope import PreparedPromptEdit, PromptEditScope
from h3_audio_t8_pkg.sampling import setup_dual_clock_sampling
from test_fast_h3_v2_core_sampler import model
from test_progressive_sampling_runtime import conditioning, latent
from test_prompt_edit_guidance import edited, sample


def _fixture():
    v = torch.arange(2 * 6 * 3 * 4, dtype=torch.float32).reshape(1, 2, 6, 3, 4)
    a = torch.arange(80, dtype=torch.float32).reshape(1, 2, 2, 20) + 1
    return v, a


@pytest.mark.parametrize("layout", ["packed", "nested"])
def test_scoped_av_preserves_zero_weight_exactly_and_gates_window_centers(layout):
    v, a = _fixture()
    m = torch.zeros((1, 6, 8))
    m[:, :4, 4:] = 1
    m[:, 4:, 4:] = 0.25
    # video centers: .5, 3, 7, 11, 15, 17.5 frames; audio .5, 1.5, ...
    # include the start and exclude a token centered exactly at end.
    scope = PromptEditScope(1.0, 2.0, 3 / 24, 11 / 24, 2.5 / 40, 8.5 / 40, video_mask=m)
    shapes = tuple(tuple(x.shape) for x in (v, a))

    def wrap(x, y):
        if layout == "packed":
            return comfy.utils.pack_latents((x, y))[0]
        return comfy.nested_tensor.NestedTensor((x, y))

    def unwrap(value):
        if layout == "packed":
            return comfy.utils.unpack_latents(value, shapes)
        return value.unbind()

    old, new = wrap(v, a), wrap(v + 8, a + 4)
    prepared = PreparedPromptEdit(scope, old, shapes)
    got_v, got_a = unwrap(prepared.blend(old, new))
    ev, ea = v.clone(), a.clone()
    ev[:, :, 1:3, :2, 2:] += 8
    ev[:, :, 1:3, 2:, 2:] += 2
    ea[..., 2:8] += 8
    assert torch.equal(got_v, ev) and torch.equal(got_a, ea)
    assert prepared.report["streams"]["video"]["time_tokens_selected"] == 2
    assert prepared.report["streams"]["audio"]["time_tokens_selected"] == 6
    assert prepared.report["layout"] == layout and prepared.branch == "both"


def test_single_stream_uses_actual_shape_and_nonselected_modality_does_not_count():
    v, a = _fixture()
    assert PreparedPromptEdit(PromptEditScope(1, 0), v).branch == "edited"
    assert PreparedPromptEdit(PromptEditScope(0, 1), v).branch == "original"
    assert PreparedPromptEdit(PromptEditScope(0, 1), a).branch == "edited"
    assert PreparedPromptEdit(PromptEditScope(1, 0), a).branch == "original"
    assert (
        PreparedPromptEdit(
            PromptEditScope(audio_strength=1, audio_start=60.0), a
        ).branch
        == "original"
    )
    assert (
        PreparedPromptEdit(PromptEditScope(video_mask=torch.zeros((3, 4))), v).branch
        == "original"
    )
    only_audio = PreparedPromptEdit(
        PromptEditScope(video_strength=1, audio_strength=-0.5), a
    )
    assert torch.equal(only_audio.blend(a, a + 2), a - 1)
    assert set(only_audio.report["streams"]) == {"audio"}


def test_per_latent_frame_masks_are_explicit_and_zero_one_are_bitwise_delegation():
    v, _ = _fixture()
    m = torch.zeros((6, 3, 4))
    m[2, 1, 1] = 1
    prepared = PreparedPromptEdit(
        PromptEditScope(mask_mode="video_latent_frames", video_mask=m), v
    )
    changed = torch.full_like(v, float("nan"))
    changed[..., 2, 1, 1] = -57.0
    out = prepared.blend(v, changed)
    target = v.clone()
    target[..., 2, 1, 1] = -57.0
    assert torch.equal(out, target)
    # The scope stores a snapshot, so feeding it to another queued workflow
    # does not change if the original upstream mask is later consumed/modified.
    scope = PromptEditScope(video_mask=m[2:3])
    m.zero_()
    assert torch.count_nonzero(scope.video_mask) == 1


@pytest.mark.parametrize(
    "options",
    [
        {"video_start": 1.0, "video_end": 1.0},
        {"audio_start": -1.0},
        {"audio_strength": float("nan")},
        {"mask_mode": "ambiguous"},
        {"video_mask": torch.full((3, 4), 2.0)},
        {"video_mask": torch.ones((1, 1, 3, 4))},
    ],
)
def test_invalid_scope_rejects_real_data_errors(options):
    with pytest.raises(ValueError):
        PromptEditScope(**options)


def test_invalid_packed_length_or_mask_frames_does_not_guess_the_layout():
    v, a = _fixture()
    packed, shapes = comfy.utils.pack_latents((v, a))
    with pytest.raises(ValueError, match="actual AV stream shapes"):
        PreparedPromptEdit(PromptEditScope(), packed)
    with pytest.raises(ValueError, match="Packed sampler input"):
        PreparedPromptEdit(PromptEditScope(), packed[..., :-1], shapes)
    with pytest.raises(ValueError, match="exactly 6"):
        PreparedPromptEdit(
            PromptEditScope(
                mask_mode="video_latent_frames", video_mask=torch.ones(4, 3, 4)
            ),
            v,
        )
    with pytest.raises(ValueError, match="one per video batch"):
        PreparedPromptEdit(PromptEditScope(video_mask=torch.ones(4, 3, 4)), v)


@pytest.mark.parametrize("strength", [0.0, 1.0])
def test_scope_extremes_match_full_core_basic_exactly_and_use_one_forward(strength):
    source = latent()
    m, sampler, sigmas = setup_dual_clock_sampling(model(), source, 3, 12.0, 3.0)
    a, b = conditioning(), edited()
    control = sample(
        BasicGuider.execute(m, b if strength else a).result[0], sampler, sigmas, source
    )
    guider = PromptEditGuider(m, a, b, edit_scope=PromptEditScope(strength, strength))
    actual = sample(guider, sampler, sigmas, source)
    assert torch.equal(actual["samples"].unbind()[0], control["samples"].unbind()[0])
    assert torch.equal(actual["samples"].unbind()[1], control["samples"].unbind()[1])
    report = json.loads(guider.report())
    assert report["edit_strength"] is None and report["physical_model_forwards"] == 3
    assert report["observed_streams"]["layout"] == "packed"
    assert all(
        c["branches"] == (["edited"] if strength else ["original"])
        for c in report["actual_predict_calls"]
    )


def test_guider_branches_receive_identical_x_and_untargeted_noise_matches_original(
    monkeypatch,
):
    v, a = _fixture()
    x, shapes = comfy.utils.pack_latents((v, a))
    guide = PromptEditGuider(
        model(),
        conditioning(),
        edited(),
        first_step=1,
        edit_scope=PromptEditScope(1.5, 0, video_mask=torch.eye(3, 4)),
    )
    guide.conds = guide.original_conds
    guide.inner_model = SimpleNamespace(latent_shapes=shapes)
    sentinel = object()
    monkeypatch.setitem(guide.model_options, "diagnostic_delegate", sentinel)
    seen = []

    def evaluate(_, conds, given, timestep, options):
        branch = options["transformer_options"]["t8_prompt_edit_branch"]
        assert given is x and options["diagnostic_delegate"] is sentinel
        seen.append(branch)
        return [x if branch == "original" else x + 4]

    monkeypatch.setattr(comfy.samplers, "calc_cond_batch", evaluate)
    opts = {
        **guide.model_options,
        "transformer_options": {"sample_sigmas": torch.tensor([1.0, 0.6, 0.2, 0.0])},
    }
    assert guide.predict_noise(x, torch.tensor([1.0]), opts) is x
    actual = guide.predict_noise(x, torch.tensor([0.6]), opts)
    nv, na = comfy.utils.unpack_latents(actual, shapes)
    assert torch.equal(nv, v + 6 * torch.eye(3, 4)) and torch.equal(na, a)
    assert seen == ["original", "original", "edited"]
    assert "t8_prompt_edit_branch" not in opts["transformer_options"]


def test_real_core_scoped_graph_keeps_wrappers_and_reuse_resets_reports():
    source = latent()
    selection, sampler, sigmas = setup_dual_clock_sampling(
        model(), source, 3, 12.0, 3.0
    )
    calls = []

    def wrapper(apply, options):
        calls.append(options["timestep"].numel())
        return apply(options["input"], options["timestep"], **options["c"])

    selection.set_model_unet_function_wrapper(wrapper)
    scope = PromptEditScope(0.0, 1.0, audio_start=0.05, audio_end=0.22)
    guide = PromptEditGuider(
        selection, conditioning(), edited(), first_step=1, edit_scope=scope
    )
    for _ in range(2):
        out = sample(guide, sampler, sigmas, source)
        assert all(torch.isfinite(x).all() for x in out["samples"].unbind())
        report = json.loads(guide.report())
        assert [row["branches"] for row in report["actual_predict_calls"]] == [
            ["original"],
            ["original", "edited"],
            ["original", "edited"],
        ]
        assert report["physical_model_forwards"] == 5
        assert guide._prepared_scope is None and guide._source_shapes is None
    assert (
        len(calls) == 10
        and selection.model_options["model_function_wrapper"] is wrapper
    )


def test_nodes_keep_existing_inputs_and_scope_is_append_only():
    nodes = asyncio.run(h3_audio_t8_pkg._PromptEditScopeExtension().get_node_list())
    assert nodes[-1] is MiniMaxH3PromptEditScopeT8
    schema = MiniMaxH3PromptEditGuiderT8.GET_NODE_INFO_V1()["input"]
    assert list(schema["required"]) == [
        "model",
        "original",
        "edited",
        "edit_strength",
        "first_step",
    ]
    assert list(schema["optional"]) == ["edit_scope"]
