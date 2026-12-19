"""End-to-end two-pass contracts without any real upscaler checkpoint."""
import json
from types import SimpleNamespace

import pytest
import torch
from comfy.nested_tensor import NestedTensor

from h3_audio_t8_pkg import latent_upscale_2d as two, learned_latent_upscale_advanced as three
from test_learned_latent_upscale_advanced import _patch_model_manager


def pair(dtype=torch.float32, mask_kind="full"):
    v = torch.ones(1, 24, 3, 4, 6)
    a = torch.ones(1, 32, 2, 7, dtype=dtype)
    mask = {"full": v.clone(), "single": v[:, :1].clone(), "pixel": torch.ones(5, 1, 64, 96)}[mask_kind]
    return {"samples": NestedTensor((v, a)), "noise_mask": NestedTensor((mask, torch.zeros_like(a)))}


def reconcile(first, template, source="legacy_policy", strength=0.0):
    return three.reconcile_two_pass_h3_latent(
        first, template, [[torch.zeros(1, 4), {}]], "auto", source, strength
    )[0]


@pytest.mark.parametrize("mask_kind", ["single", "pixel"])
def test_native_mask_survives_template_and_final_audio_check(mask_kind):
    template = pair(mask_kind=mask_kind)
    joined = reconcile(pair(), template)
    assert joined["noise_mask"].unbind()[0] is template["noise_mask"].unbind()[0]
    output, report = three.audit_two_pass_h3_audio(joined, joined, 0., True, 0.)
    assert output["samples"].unbind()[1] is template["samples"].unbind()[1]
    assert json.loads(report)["audio_relocked_exact"]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_partial_strength_is_compared_in_mask_storage_precision(dtype):
    data = reconcile(pair(dtype), pair(), "first_pass", .35)
    out, report = three.audit_two_pass_h3_audio(data, data, .35, True, 0.)
    assert out is data and not json.loads(report)["locked_mode"]
    # One deliberately different mask entry must not hide in a broad tolerance.
    m = data["noise_mask"].unbind()[1]
    m[..., 0] = torch.nextafter(m[..., 0], torch.ones_like(m[..., 0]))
    with pytest.raises(ValueError, match="expected_audio_strength"):
        three.audit_two_pass_h3_audio(data, data, .35, True, 0.)


@pytest.mark.parametrize("stream", [0, 1])
def test_nan_mask_cannot_pass_audio_lock_or_be_reported_as_json(stream):
    bad = pair()
    bad["noise_mask"].unbind()[stream].flatten()[0] = float("nan")
    with pytest.raises(ValueError, match="mask"):
        three.audit_two_pass_h3_audio(bad, bad, 0., True, 0.)


@pytest.mark.parametrize("stream", [0, 1])
def test_bad_template_mask_is_not_forwarded(stream):
    bad = pair()
    bad["noise_mask"].unbind()[stream].flatten()[0] = float("nan")
    with pytest.raises(ValueError, match="mask"):
        reconcile(pair(), bad)


def test_template_audio_checked_only_when_it_is_selected():
    bad = pair()
    bad["samples"].unbind()[1].flatten()[0] = float("inf")
    first = pair()
    with pytest.raises(ValueError, match="audio"):
        reconcile(first, bad)
    selected = reconcile(first, bad, "first_pass")
    assert selected["samples"].unbind()[1] is first["samples"].unbind()[1]


def test_zero_tolerance_does_not_round_away_real_changes():
    first, second = pair(torch.float64), pair(torch.float64)
    second["samples"].unbind()[1][..., -1] += 1e-10
    with pytest.raises(ValueError, match="locked audio changed"):
        three.audit_two_pass_h3_audio(first, second, 0., True, 0.)


def test_large_finite_delta_does_not_emit_infinite_rmse():
    first, second = pair(), pair()
    second["samples"].unbind()[1].fill_(1e25)
    _, raw = three.audit_two_pass_h3_audio(first, second, 0., False, 0.)
    assert json.loads(raw)["audio_rmse"] == pytest.approx(1e25)
    assert "Infinity" not in raw


@pytest.mark.parametrize("which", ["2d", "3d"])
@pytest.mark.parametrize("fault", ["broadcast", "channels", "overflow", "valid"])
def test_prediction_contract_before_frame_assignment_and_after_cast(monkeypatch, which, fault):
    def predict(value, target):
        dims = list(value.shape[:3]) + list(target[-2:])
        if fault == "broadcast":
            dims[2] = 1
        if fault == "channels":
            dims[1] = 1
        return value.new_full(dims, 1e6 if fault == "overflow" else .25)

    class Model:
        resizer = SimpleNamespace(conv_in=SimpleNamespace(out_channels=32), tier_dim=1)
        temporal_blocks = ()

        def _forward_full(self, value, target, tier):
            return predict(value, target)

        def __call__(self, value, scale, target):
            return predict(value, target)

    patcher, unloads = _patch_model_manager(monkeypatch, Model())
    entry = three._CachedModel(patcher, None, "fixture", "fp32", {})
    monkeypatch.setattr(two, "_load", lambda *_: (entry, False))
    monkeypatch.setattr(two, "_forget", lambda *_: None)
    sample = pair()
    v, a = sample["samples"].unbind()
    sample["samples"] = NestedTensor((v.half(), a))

    def run():
        if which == "2d":
            return two.upscale_2d(sample, "test", precision="fp32", chunk_frames=2, release_policy="keep_loaded")
        return three.learned_upscale_h3_av_latent(
            sample, "test", "scale_by", 2., .6, 192, 128, "preserve_source", 1.05, "fp32", "keep_loaded"
        )

    if fault == "valid":
        result, w, h, _ = run()
        frames, audio = result["samples"].unbind()
        assert torch.isfinite(frames).all() and frames.dtype == torch.float16
        assert frames.shape == (1, 24, 3, h // 16, w // 16) and audio is a and not unloads
    else:
        with pytest.raises(RuntimeError, match="shape|NaN|Inf"):
            run()
        assert unloads == [patcher]
    assert torch.equal(sample["samples"].unbind()[0], v.half())
