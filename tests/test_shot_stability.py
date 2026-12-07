import json
from hashlib import sha256

import numpy as np
import pytest
import torch

from h3_audio_t8_pkg.h3_t8 import nodes_shot_stability as nodes
from h3_audio_t8_pkg.h3_t8 import shot_stability as shots


def plan(*ranges, protect=()):
    return json.dumps({"shots": [dict(start=a, end=b, mode=m) for a, b, m in ranges], "protect": protect})


def image(levels):
    return torch.tensor(levels, dtype=torch.float32)[:, None, None, None].expand(-1, 16, 32, 3).contiguous()


def test_guard_splits_both_sides_and_never_passes_flash_or_cut_to_core(monkeypatch):
    x = image([.18, .22, .92, .24, .21, .41, .43, .38])
    before = x.clone()
    flow = object()
    calls = []

    def core(model, part, guide, *args):
        assert model is flow and guide is None
        calls.append(part[:, 0, 0, 0].tolist())
        return part + .01

    monkeypatch.setattr(shots, "_native_deflicker", core)
    layout = plan((0, 5, "core_deflicker"), (5, 8, "core_deflicker"), protect=[[2, 3]])
    out, report = shots.stabilize_shots(x, layout, optical_flow=flow)
    assert calls == [x[a:b, 0, 0, 0].tolist() for a, b in [(0, 2), (3, 5), (5, 8)]]
    assert x.equal(before) and x[2].equal(out[2])
    assert torch.equal(x[-1] + .01, out[-1])
    assert not report["temporal_processing_crosses_cuts"]
    assert [(r["start"], r["end"]) for r in report["spans"]] == [(0, 2), (2, 3), (3, 5), (5, 8)]


def test_staged_bypass_and_disabled_core_do_not_load_core(monkeypatch):
    def forbidden(*_):
        pytest.fail("Do not load a model for bypass or zero strength")

    monkeypatch.setattr(shots, "_native_deflicker", forbidden)
    x = image([.16, .25, .26])
    out, report = shots.stabilize_shots(x, plan())
    assert out.data_ptr() == x.data_ptr() and not report["spans"][0]["applied"]
    out, report = shots.stabilize_shots(x, plan((0, 3, "core_deflicker")), core_strength=0)
    assert out.data_ptr() == x.data_ptr() and not report["spans"][0]["applied"]


def test_paired_color_preserves_source_light_and_first_frame_can_hold_it():
    guide = image([.30, .42, .51, .57])
    raw = image([.18, .61, .27, .37])
    mask = torch.zeros(4, 16, 32)
    mask[1:, 1:-1, 4:24] = 1
    paired, meta = shots.stabilize_shots(raw, plan((0, 4, "paired_color")), guide_frames=guide, color_mask=mask)
    pinned, meta2 = shots.stabilize_shots(raw, plan((0, 4, "first_frame")), guide_frames=guide, color_mask=mask)
    assert paired[mask == 0].equal(raw[mask == 0]) and pinned[mask == 0].equal(raw[mask == 0])
    torch.testing.assert_close(paired[mask > 0], guide[mask > 0], atol=3e-5, rtol=0)
    torch.testing.assert_close(pinned[mask > 0], torch.full_like(pinned[mask > 0], .42), atol=3e-5, rtol=0)
    assert meta["spans"][0]["color_reference_frame"] == meta2["spans"][0]["color_reference_frame"] == 1


def test_combined_route_delegates_in_order_and_does_not_guess_guide(monkeypatch):
    raw = image([.15, .2, .25])
    guide = image([.31, .34, .37])
    flow = object()
    seen = []

    def core(model, arr, paired, *args):
        assert model is flow and paired.equal(guide)
        seen.append("core")
        return arr + .1

    def color(arr, source, mask, ref, **kwargs):
        assert arr.equal(raw + .1) and source.equal(guide) and ref.equal(guide[:1])
        assert kwargs["follow_source_lighting"]
        seen.append("color")
        return source, '{"applied": true}'

    monkeypatch.setattr(shots, "_native_deflicker", core)
    monkeypatch.setattr(shots, "stabilize_masked_color", color)
    out, data = shots.stabilize_shots(
        raw, plan((0, 3, "core_then_paired")), optical_flow=flow, guide_frames=guide, flow_uses_guide=True)
    assert seen == ["core", "color"] and out.equal(guide)
    assert len(data["spans"][0]["applied"]) == 2


@pytest.mark.parametrize("bad", [
    plan((1, 3, "bypass")),
    plan((0, 2, "bypass")),
    plan((0, 2, "bypass"), (1, 3, "first_frame")),
    plan((0, 3, "bypass"), protect=[[2, 4]]),
    plan((0, 3, "bypass"), protect=[[0, 2], [1, 3]]),
    plan((0, 3, "unknown")),
    plan((False, 3, "bypass")),
])
def test_bad_frame_contract_never_truncates_or_skips_a_shot(bad):
    with pytest.raises(ValueError):
        shots.shot_spans(bad, 3)


def test_wrong_native_return_length_fails_instead_of_patching_tail(monkeypatch):
    x = image([.2, .3, .4])
    monkeypatch.setattr(shots, "_native_deflicker", lambda *_: x[:-1])
    with pytest.raises(ValueError, match="native Core result"):
        shots.stabilize_shots(x, plan((0, 3, "core_deflicker")), optical_flow=object())


def test_port_validations_do_not_require_models_for_color_only():
    x = image([.2, .4, .3])
    with pytest.raises(ValueError, match="same-timeline guide"):
        shots.stabilize_shots(x, plan((0, 3, "paired_color")))
    with pytest.raises(ValueError, match="OPTICAL_FLOW"):
        shots.stabilize_shots(x, plan((0, 3, "core_deflicker")))
    with pytest.raises(ValueError, match="24 fps"):
        shots.stabilize_shots(x, plan(), fps=25)
    assert shots.stabilize_shots(x, plan((0, 3, "first_frame")))[0].shape == x.shape


def test_real_exact_export_keeps_last_frame_and_original_pcm(tmp_path, monkeypatch):
    x = image([.2, .4, .9, .6, .35])
    track = {"sample_rate": 48000, "waveform": torch.linspace(-.07, .07, 20000).reshape(1, 2, 10000)}
    monkeypatch.setattr(nodes.folder_paths, "get_output_directory", lambda: str(tmp_path))
    result = nodes.MiniMaxH3ShotStabilityDeliveryT8.execute(
        x, plan((0, 3, "first_frame"), (3, 5, "bypass"), protect=[[2, 3]]),
        "test", original_audio=track)
    frames, _, _, raw = result.result
    info = json.loads(raw)
    assert frames[2:].equal(x[2:]) and info["native_frames"] == 5
    expected = np.ascontiguousarray(track["waveform"][0].T.numpy(), dtype="<f4").tobytes()
    assert info["master"]["decoded_pcm"]["sha256"] == sha256(expected).hexdigest()
    assert info["preview"]["lossy"]
