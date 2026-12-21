from types import SimpleNamespace

import pytest
import torch

from h3_audio_t8_pkg.acceleration_probe import (
    audio_observation, capture_steps, delivery_snapshot, timed_method, value_range_probe,
)


def test_layout_cold_start_never_reuses_text_peak_or_prior_request():
    spans = [("text", 0, 2), ("audio", 2, 6), ("reference", 6, 7)]
    chunks = [torch.zeros(2, 3), torch.ones(2, 3), torch.tensor([[0.], [100.], [2.]])]
    result = value_range_probe(chunks, spans)
    assert result["out_of_first_range"] == ["audio", "reference"]
    assert result["segments"]["audio"] == dict(peak=100., rows=4)
    assert value_range_probe([torch.zeros(5, 2)], [("audio", 0, 5)])["out_of_first_range"] == []
    with pytest.raises(ValueError):
        value_range_probe(chunks[:2], spans)


def test_waveform_stereo_tail_peak():
    sound = torch.sin(2 * torch.pi * 60 * torch.arange(16001) / 16000).view(1, 1, -1).repeat(1, 2, 1) * .5
    sound[:, 1, -1] = 1.25
    data = audio_observation(sound, 16000)
    assert data["energy_fraction_40_130_hz"] > .99
    assert data["peak"] == 1.25 and data["at_full_scale"] == 1
    assert not data["quality_accepted"]
    assert audio_observation(sound * 0, 16000)["energy_fraction_40_130_hz"] is None
    with pytest.raises(ValueError):
        audio_observation(sound * float("nan"), 16000)


def test_buffers_are_not_conflated(tmp_path):
    result = delivery_snapshot(tmp_path, width=512, height=896, frames=362, inflight=2)
    assert result["projected_inflight_rgb8_bytes"] == 512*896*3*2
    assert result["projected_rgb32f_bytes"] == 512*896*3*4*362
    assert result["available_ram_bytes"] > 0


def test_timing_restores_instance_on_exception():
    class Example:
        def call(self, v):
            return v
    obj = Example()
    spans = []
    with pytest.raises(KeyError), timed_method(obj, 'call', spans, 'decode', lambda: None):
        assert obj.call(3) == 3
        raise KeyError
    assert 'call' not in vars(obj)
    assert spans[0]['name'] == 'decode'


def test_capture_preserves_noise_and_callback(tmp_path):
    from comfy.nested_tensor import NestedTensor
    from comfy.utils import pack_latents
    from safetensors.torch import load_file
    noise = NestedTensor([torch.randn(1, 24, 1, 8, 8), torch.randn(1, 8, 5)])
    packed = pack_latents(noise.unbind())[0]
    log, records = [], []
    def sample(n, latent, callback):
        assert n is noise
        callback(0, packed, packed, 2)
        callback(1, packed, packed, 2)
        return latent
    guider = SimpleNamespace(sample=sample)
    with capture_steps(guider, tmp_path, {0}, records):
        assert guider.sample(noise, noise, callback=lambda i, *_: log.append(i)) is noise
    assert guider.sample is sample and log == [0, 1]
    assert len(records) == 5
    assert torch.equal(load_file(tmp_path / "step002_state.safetensors")["audio"], noise.unbind()[1])
