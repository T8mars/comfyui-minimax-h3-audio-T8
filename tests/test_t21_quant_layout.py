import json

import pytest
import torch

from h3_audio_t8_pkg import h3_fun_control_advanced as fun
from h3_audio_t8_pkg.quantization_layout import align_legacy, describe_quantization
from test_fun_control_quant_selection import fixture_state


def test_exact_beats_prefix_and_ambiguous_is_not_guessed():
    config = {"format": "int8_tensorwise"}
    weights = {"x.weight": None, "diffusion_model.x.weight": None}
    assert align_legacy({"x": config}, weights) == {"x": config}
    with pytest.raises(ValueError, match="found 2"):
        align_legacy({"model.diffusion_model.x": config}, weights)
    assert align_legacy({"x": config}, {"diffusion_model.x.weight": None}) == {"diffusion_model.x": config}
    with pytest.raises(ValueError, match="Conflicting"):
        align_legacy({"x": config, "diffusion_model.x": dict(config, convrot=True)}, {"x.weight": None})


def test_native_marker_not_replaced_by_matching_legacy():
    state, config = fixture_state()
    key = "control_blocks.0.attn.qkv_proj"
    marker = torch.tensor(list(json.dumps(config).encode()), dtype=torch.uint8)
    state[key + ".comfy_quant"] = marker
    meta = {"_quantization_metadata": json.dumps({"layers": {"model.diffusion_model." + key: config}})}
    orig = dict(meta)
    result, _ = fun._normalize_fun_quantization(state, meta)
    assert meta == orig and result[key + ".comfy_quant"] is marker
    report = describe_quantization(state, meta)
    assert report["aliases_resolved"] == report["overlaps_requiring_value_check"] == 1
    assert not report["execution_verified"]
    meta["_quantization_metadata"] = json.dumps({"layers": {"diffusion_model." + key: dict(config, group_size=32)}})
    with pytest.raises(ValueError, match="Conflicting"):
        fun._normalize_fun_quantization(state, meta)


@pytest.mark.parametrize("raw", ["{", "null", '{"layers":{"x":false}}', '{"layers":{"z":{"format":"a"}}}'])
def test_invalid_declaration_is_diagnostic_not_blocking(raw):
    report = describe_quantization({"x.weight": {}}, {"_quantization_metadata": raw})
    assert report["legacy"] == "invalid" and not report["execution_verified"]
