from types import SimpleNamespace

import pytest
import torch
from torch import nn

from h3_audio_t8_pkg.acceleration_campaign import decision
from h3_audio_t8_pkg.acceleration_residency import placement, observe_placement


class Patcher:
    def __init__(self):
        self.net = nn.Linear(4, 2)
        self.callbacks = {}

    def get_model_object(self, _):
        return self.net

    def loaded_size(self):
        return 128

    def lowvram_patch_counter(self):
        return 1

    def partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
        return device_to, extra_memory, force_patch_weights

    def add_callback_with_key(self, kind, key, cb):
        self.callbacks[kind, key] = cb

    def remove_callbacks_with_key(self, kind, key):
        del self.callbacks[kind, key]


def test_ceiling_never_increases_core_budget_and_does_not_escape():
    model = Patcher()
    prior = placement(model)
    with pytest.raises(OSError), observe_placement(model, 1) as result:
        assert model.partially_load("gpu", 256) == ("gpu",256,False)
        assert model.partially_load("gpu", 2**24,True) == ("gpu",2**20-128,True)
        model.net.weight_function = [SimpleNamespace()]
        next(iter(model.callbacks.values()))(model)
        assert result["placements"][0]["placement_sha256"] != prior["placement_sha256"]
        raise OSError("abort")
    assert not model.callbacks and 'partially_load' not in vars(model)


def test_placement_and_activation_are_independent_gates():
    def run(code, rows):
        return (dict(experiment=dict(rows=rows, python_returns={"dit":8},
            residency={"placements":[{"placement_sha256":code}]})),None)
    base = [run("a", 0)]
    checks = [{"input_noise.safetensors":{"numeric_pass":True}, "final.safetensors":{"numeric_pass":True}}]
    result = decision([run("b", 1024)],base,checks,{"meets_time_target":True})
    assert set(result["reasons"]) == {"row_chunk_zero_hits", "weight_placement_changed"}
    assert not result["eligible_as_exact_time_candidate"]
    result = decision(base,base,checks,{"meets_time_target":True})
    assert result["eligible_as_exact_time_candidate"] and not result["auto_enable"]
    checks[0]["final.safetensors"]["numeric_pass"] = False
    assert not decision(base,base,checks,{"meets_time_target":True})["eligible_as_exact_time_candidate"]
