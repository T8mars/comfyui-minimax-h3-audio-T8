"""The promotion adds an opt-in recipe, not a model/provenance allow-list."""
from pathlib import Path

import pytest
from safetensors.torch import save_file
import torch

from h3_audio_t8_pkg.h3_t8 import anyflow2_contract as af


def _heads(factor=1.0):
    out = {}
    for name, width in zip(af.NATIVE_HEADS, (96, 32)):
        a = torch.zeros(1, 5376, dtype=torch.bfloat16)
        a[0, 0] = factor
        out[name + ".lora_A.weight"] = a
        out[name + ".lora_B.weight"] = torch.ones(width, 1, dtype=torch.bfloat16)
    return out


def test_metadata_disagreement_reports_but_keeps_each_user_slot(tmp_path: Path):
    body = tmp_path / "independent_adapter.safetensors"
    save_file({"blocks.0.mlp.fc1.lora_A.weight": torch.ones(2, 3),
               "blocks.0.mlp.fc1.lora_B.weight": torch.ones(4, 2)}, body,
              metadata={"base": "different backbone", "source": "manual"})
    heads = []
    for i in range(4):
        p = tmp_path / f"arbitrary-{i}.safetensors"
        save_file(_heads(i + 1), p, metadata={"base": "unknown", "source": "custom",
                                             "conversion": f"producer says step {4-i}"})
        heads.append(p)
    pack = af.load_split_release(body, tuple(heads))
    assert len(pack.metadata_warnings) == 12
    assert [group[af.NATIVE_HEADS[0] + ".lora_A.weight"][0, 0].item() for group in pack.heads] == [1, 2, 3, 4]
    bad = _heads()
    bad[af.NATIVE_HEADS[1] + ".lora_B.weight"] = torch.ones(31, 1, dtype=torch.bfloat16)
    save_file(bad, heads[0])
    with pytest.raises(ValueError, match="projection dimensions"):
        af.load_split_release(body, tuple(heads))


class _CallerSuppliedH3:
    pdd_steps = 1

    def adaln_proj(self, t_emb):
        return None, None

    def _modulate(self, x, shift, scale, seg):
        return x[seg[0]:seg[1]]

    def video_out(self, rows):
        raise AssertionError("The caller's existing projection must not be bypassed")

    audio_out = video_out


def test_compatible_unknown_projection_is_called_once_and_composes():
    calls = []
    def previous(x, t, vs, az, sigma, sigmas, grids):
        calls.append((t, vs, az, grids))
        return torch.full((1, 96), 10.), torch.full((2, 32), 20.)

    recipe = af.Release("split", {}, tuple(_heads(i + 1) for i in range(4)))
    reporter = []
    node = af.make_final_forward(_CallerSuppliedH3(), recipe, reporter.append, previous_forward=previous)
    _, (video, audio), _ = af.evaluation_clocks()
    x = torch.zeros(3, 5376)
    x[:, 0] = 1
    for i, level in enumerate(video[:-1]):
        v, a = node(x, "temb", (0, 1), (1, 3), level, video, "native-grids")
        torch.testing.assert_close(v, torch.full_like(v, 11.+i))
        torch.testing.assert_close(a, torch.full_like(a, 21.+i))
        assert reporter[-1]["audio_sigma_interval"] == audio[i:i+2].tolist()
    assert len(calls) == 4 and all(row[-1] == "native-grids" for row in calls)
    assert [row["step"] for row in reporter] == [1, 2, 3, 4]
    assert node.anyflow2_delegates_previous


def test_delegated_actual_bad_geometry_is_not_hidden():
    _, (video, _), _ = af.evaluation_clocks()
    recipe = af.Release("split", {}, tuple(_heads() for _ in range(4)))
    node = af.make_final_forward(_CallerSuppliedH3(), recipe, previous_forward=lambda *args: (torch.ones(2,96), None))
    with pytest.raises(ValueError, match="return both video and audio"):
        node(torch.zeros(3, 5376), None, (0, 1), (1, 3), video[0], video, None)
    node = af.make_final_forward(_CallerSuppliedH3(), recipe,
                                 previous_forward=lambda *args: (torch.ones(2,96), torch.ones(2,32)))
    with pytest.raises(ValueError, match="incompatible target rows"):
        node(torch.zeros(3, 5376), None, (0, 1), (1, 3), video[0], video, None)


def test_release_grid_is_a_computation_contract_not_model_admission():
    raw, (video, audio), _ = af.evaluation_clocks()
    assert raw.shape == audio.shape == (5,)
    assert all(af.release_step(sigma, video) == i for i, sigma in enumerate(video[:-1]))
    with pytest.raises(ValueError, match="original four-interval"):
        af.release_step(video[0], torch.linspace(1,0,6))


def test_public_setup_preserves_caller_selected_model_and_order(monkeypatch):
    from h3_audio_t8_pkg.h3_t8 import nodes_anyflow2 as nodes

    model, latent = object(), {"samples": object()}
    calls = []
    pack = af.Release("split", {}, (), ("metadata-only",))
    monkeypatch.setattr(nodes, "_path", lambda name: "/models/" + name)
    def load(body, heads):
        calls.append((body, heads))
        return pack
    def finish(bound, av, release, names):
        assert bound is model and av is latent and release is pack
        return names
    monkeypatch.setattr(nodes, "load_split_release", load)
    monkeypatch.setattr(nodes, "_finish", finish)
    names = ["custom_body", "z", "y", "x", "w"]
    assert nodes.MiniMaxH3AnyFlow2SplitSetupEXPT8.execute(model, latent, *names) == names
    assert calls == [("/models/custom_body", ("/models/z", "/models/y", "/models/x", "/models/w"))]
