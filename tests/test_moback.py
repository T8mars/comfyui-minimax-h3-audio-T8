"""Clip/guide and audio contract tests. Stub diffusion is explicitly not GPU proof."""
from fractions import Fraction
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from comfy_api.latest import InputImpl, Types

from h3_audio_t8_pkg import moback as mb
from h3_audio_t8_pkg.nodes_moback import MiniMaxH3MoBackAnchorsT8 as Anchors
from h3_audio_t8_pkg.nodes_moback import MiniMaxH3MoBackEditT8 as Edit
from h3_audio_t8_pkg.moback_vendor.moback_core.sampler import LightX2VFourStep


def frames(n=14):
    return torch.arange(n, dtype=torch.float32)[:, None, None, None].expand(n, 8, 16, 3) / n


SPEC = SimpleNamespace(high_path=Path("hi"), low_path=Path("lo"))


@pytest.mark.parametrize("task", [0, 1, 2])
def test_edit_clock_and_anchors(monkeypatch, task):
    images = frames()
    ids = [9, 3, 1]
    rate = Fraction(24000, 1001)
    sample = dict(sample_rate=48000, waveform=torch.arange(48000).reshape(1, 1, -1).float())
    video = InputImpl.VideoFromComponents(Types.VideoComponents(images=images, frame_rate=rate, audio=sample))
    refs, anchors = Anchors.execute("9，3,1", video=video).result
    assert torch.equal(refs, images[ids]) and anchors == "9,3,1"
    def run(spec, **args):
        assert args["task"] == "ABC"[task]
        assert args["anchor_local_indices"] == ([4, 1, 0] if task else [])
        assert args["fps"] == float(rate / 2)
        assert args["prompt"] == "保持主体"
        assert args["source_frames"].shape[0] == 9
        assert torch.equal(args["source_frames"][-1], images[11])
        assert (args["reference_frames"] is None) == (task == 0)
        return args["source_frames"]
    monkeypatch.setattr(mb, "infer", run)
    out, result, fps, report = Edit.execute(
        SPEC, mb.MODES[task], "保持主体", video=video, start=1, stride=2, num_frames=6,
        anchor_frames=anchors if task else "", reference_images=refs if task else None).result
    assert torch.equal(result, images[1:12:2])
    comp = out.get_components()
    assert comp.frame_rate == rate / 2 and fps == float(rate / 2)
    assert torch.equal(comp.audio["waveform"], sample["waveform"][..., 2002:26026])
    assert json.loads(report)["pad"] == 3


@pytest.mark.parametrize("index", ["-1", "1,1", "2.0", "1,2,", "0,1,2,3", "100", ""])
def test_bad_anchors(index):
    with pytest.raises(ValueError):
        Anchors.execute(index, images=frames())


@pytest.mark.parametrize("code,refs,anchors", [(0, 1, "0"), (1, 0, ""), (2, 2, "0"),
                                                (2, 1, "3"), (1, 1, "10")])
def test_invalid_guidance(code, refs, anchors):
    with pytest.raises(ValueError):
        mb.prepare(mb.MODES[code], "x", frames(), 0, 5, 2, frames(refs) if refs else None, anchors, "strict")


def test_ref_fit_and_empty_count():
    ref = frames(1)[:, ::2]
    args = (mb.MODES[1], "<Picture 1>", frames(), 1, 0, 1, ref, "")
    with pytest.raises(ValueError, match="resize"):
        mb.prepare(*args, "strict")
    clip, guide, ids, count = mb.prepare(*args, "resize")
    assert ids == [0] and count == len(clip) == 13 and guide.shape[1:] == clip.shape[1:]
    with pytest.raises(ValueError, match="Picture"):
        mb.prepare(mb.MODES[0], "<Picture 1>", frames(), 0, 1, 1, None, "", "strict")


def test_reject_invalid_and_nonfinite(monkeypatch):
    with pytest.raises(ValueError):
        mb.source(object(), frames(), None, 24)
    with pytest.raises(ValueError):
        mb.source(None, None, None, 24)
    with pytest.raises(ValueError):
        mb.prepare(mb.MODES[0], "x", frames(), 1, 20, 1, None, "", "strict")
    monkeypatch.setattr(mb, "infer", lambda spec, **kw: kw["source_frames"] * float("nan"))
    with pytest.raises(RuntimeError):
        Edit.execute(SPEC, mb.MODES[0], "x", images=frames())


def test_turbo_schedule():
    scheduler = LightX2VFourStep("cpu", shift=5)
    torch.testing.assert_close(scheduler.sigmas, torch.tensor([1., .9375, 5/6, .625]))
    x = torch.ones(1)
    for t in scheduler.timesteps:
        x, = scheduler.step(torch.ones(1), t, x)
    assert x.abs().item() < 1e-6 and scheduler.index == 4
    with pytest.raises(ValueError):
        scheduler.step(x, scheduler.timesteps[0], x)
