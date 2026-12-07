import json
from types import SimpleNamespace

import pytest
import torch
from comfy.nested_tensor import NestedTensor
from comfy.quant_ops import QuantizedTensor
from comfy.ops import _quantized_apply
from h3_audio_t8_pkg import hyperflow_two_pass_advanced as stage
from test_hyperflow_advanced import _Model


def test_split_keeps_parameter_version_counters_inside_ambient_inference_mode(monkeypatch):
    model = _Model()
    latent = {'samples': NestedTensor((torch.zeros(1, 24, 2, 2, 2), torch.zeros(1, 32, 2, 4)))}
    seen = []
    restores = []
    layer = torch.nn.Module()
    q = QuantizedTensor.from_float(torch.randn(8, 8), 'TensorWiseINT8Layout')
    layer.register_parameter('weight', torch.nn.Parameter(q, requires_grad=False))
    def setup(m, av, p, **kwargs):
        return (m, SimpleNamespace(plan=p, endpoints=kwargs), p.video_segment)
    def sample(m, noise, cfg, sampler, sigmas, positive, negative, current, **kwargs):
        # Exercise the current Core's actual quantized Parameter registration operation
        # with a real INT8 Tensor subclass while avoiding a full model load on CPU.
        _quantized_apply(layer, lambda v: v.clone())
        seen.append((sampler.plan.start_interval, torch.is_inference_mode_enabled(), torch.is_grad_enabled()))
        assert not layer.weight.is_inference()
        if sampler.plan.start_interval == 0:
            sampler.endpoints['endpoint_capture'](torch.zeros((1, 1, 16)))
        else:
            assert torch.isfinite(sampler.endpoints['x_sigma_override']()).all()
        for step in range(len(sigmas)-1):
            kwargs['callback'](step, None, None, len(sigmas)-1)
        return current
    monkeypatch.setattr(stage, 'setup_hyperflow_sampler', setup)
    monkeypatch.setattr(stage.comfy.sample, 'sample_custom', sample)
    monkeypatch.setattr(stage, '_restore_stage_objects', restores.append)
    with torch.inference_mode():
        out, rep = stage.sample_hyperflow_split(model, model, [[torch.ones(1), {}]], latent, seed=7)
        assert torch.is_inference_mode_enabled()
    assert seen == [(0, False, False), (4, False, False)]
    assert restores == [model, model]
    assert out['samples'].unbind()[0].shape == latent['samples'].unbind()[0].shape
    assert json.loads(rep)['stage_nfe'] == [4,4]
