"""Exercise the installed Core, including native guide numbering and audio pairing."""
import json
from pathlib import Path

import pytest
import torch

from comfy_extras import nodes_minimax_h3 as core
from h3_audio_t8_pkg.h3_t8.nodes_everworld import (
    MiniMaxH3EverWorldConditioningT8 as Condition,
    MiniMaxH3EverWorldRefineT8 as Refine,
    MiniMaxH3EverWorldTurboT8 as Turbo,
)


class RecordingClip:
    def tokenize(self, prompt, **inputs):
        self.prompt, self.inputs = prompt, inputs
        return {"test": prompt}

    def encode_from_tokens_scheduled(self, tokens):
        return [[torch.zeros(1, 1, 8), {}]]


class Video:
    def encode(self, images):
        n, h, w, _ = images.shape
        return torch.zeros(1, 24, 1 if n == 1 else core.video_latent_t(n), h // 16, w // 16)


class Audio:
    audio_sample_rate = 32000

    def encode(self, wav):
        return torch.zeros(1, 32, 2, 8)


def condition(**inputs):
    clip = RecordingClip()
    result = Condition.execute(clip, Video(), Audio(), "ordinary prompt", 128, 64, 22, **inputs)
    assert clip.prompt == "ordinary prompt"
    return clip.inputs, *result.result


@pytest.mark.parametrize("steps", range(1, 7))
def test_exact_recipe_and_independent_tail(steps):
    sampler, full, tail, report = Turbo.execute(steps).result
    expected = torch.tensor([1., .972972973, .923076923, .8, .571428571, .333333333, 0.])
    assert sampler.sampler_function.__name__ == "sample_lcm"
    assert torch.equal(full, expected) and torch.equal(tail, expected[-steps-1:])
    assert json.loads(report)["refine_steps"] == steps
    tail.zero_()
    assert torch.equal(full, expected)


@pytest.mark.parametrize("steps", [0, 7, 1.5, True])
def test_invalid_tail(steps):
    with pytest.raises(ValueError, match="refine_steps"):
        Turbo.execute(steps)


@pytest.mark.parametrize("first,last,refs,task", [
    (0, 0, 0, "T2VA"), (1, 0, 0, "I2VA"), (0, 1, 0, "L2VA"),
    (1, 1, 0, "FL2VA"), (0, 0, 1, "Ref2VA"), (1, 0, 1, "Compose2VA"),
    (0, 1, 1, "Compose2VA"), (1, 1, 1, "Compose2VA"),
])
def test_native_modes_and_spatial_reanchor(first, last, refs, task):
    f = torch.zeros(1, 64, 128, 3)
    l = torch.ones_like(f)
    media = {"ref_image_1": l, "ref_image_0": f} if refs else {}
    encoded, positive, low, stage, mode = condition(
        first_frame=f if first else None, last_frame=l if last else None, ref_images=media)
    assert mode == task
    if refs:
        items = encoded["minimax_ref_items"]
        assert len(items) == 2 and items[0]["data"].mean() < items[1]["data"].mean()
        assert len(positive[0][1]["minimax_refs"]) == 2
    else:
        assert len(encoded["images"]) == first + last
    high = core._empty_av_latent(192, 96, 22)[0]
    high["samples"].tensors[1].fill_(0.42)
    new, output = Refine.execute(stage, high).result
    assert output is high and (output["samples"].tensors[1] == .42).all()
    assert new[0][0] is positive[0][0]
    assert new[0][1].get("minimax_refs") is positive[0][1].get("minimax_refs")
    anchors = new[0][1].get("minimax_keyframes", [])
    assert [a["resolved_frame_index"] for a in anchors] == [0] * first + [21] * last
    assert all(a["latent"].shape[-2:] == (6, 12) for a in anchors)
    assert all(a["latent"].shape[-2:] == (4, 8) for a in positive[0][1].get("minimax_keyframes", []))
    assert low["samples"].tensors[0].shape[-2:] == (4, 8)


def test_reference_video_with_paired_sound_and_standalone_audio():
    wav = {"sample_rate": 32000, "waveform": torch.zeros(1, 2, 64000)}
    inputs, positive, _, _, mode = condition(
        ref_videos={"ref_video_1": torch.zeros(56, 64, 128, 3)},
        ref_video_audios={"ref_video_audio_1": wav}, ref_audios={"ref_audio_0": wav})
    assert mode == "Ref2VA"
    assert [r["type"] for r in inputs["minimax_ref_items"]] == ["audio", "video", "audio"]
    assert [r["kind"] for r in positive[0][1]["minimax_refs"]] == ["video_audio", "audio"]


def test_mismatched_geometry_and_orphan_sound_are_not_ignored():
    _, _, _, stage, _ = condition()
    with pytest.raises(ValueError, match="duration"):
        Refine.execute(stage, core._empty_av_latent(192, 96, 39)[0])
    with pytest.raises(ValueError, match="joint"):
        Refine.execute(stage, {"samples": torch.zeros(1)})
    with pytest.raises(ValueError, match="same index"):
        condition(ref_video_audios={"ref_video_audio_1": {}})


def test_real_native_lcm_and_unmodified_user_model():
    from test_fast_h3_v2_core_sampler import model
    from test_progressive_sampling_runtime import latent, conditioning
    from comfy_extras.nodes_custom_sampler import BasicGuider, RandomNoise, SamplerCustomAdvanced
    bare = model()
    original = bare.get_model_object("model_sampling")
    sampler, full, tail, _ = Turbo.execute(2).result
    noise = RandomNoise.execute(31).result[0]
    source = latent()
    for schedule in (full, tail):
        guider = BasicGuider.execute(bare, conditioning()).result[0]
        source = SamplerCustomAdvanced.execute(noise, guider, sampler, schedule, source).result[0]
        assert all(torch.isfinite(t).all() for t in source["samples"].tensors)
        assert bare.get_model_object("model_sampling") is original


@pytest.mark.parametrize("filename", ["01_Turbo_6", "02_Turbo_6plus2", "03_MultiRef_6plus2", "04_Compose_6plus2"])
def test_workflow_uses_one_model_one_seed_and_the_right_tail(filename):
    directory = Path(__file__).resolve().parents[1] / "examples/workflows/112-everworld-omni"
    graph = json.loads((directory / (filename + ".json")).read_bytes())
    nodes = {node["id"]: node for node in graph["nodes"]}
    links = {edge[0]: edge for edge in graph["links"]}

    def source(node_id, port):
        port = next(e for e in nodes[node_id]["inputs"] if e["name"] == port)
        return links[port["link"]][1:3]

    for index, a, a_slot, b, b_slot, kind in links.values():
        output = nodes[a]["outputs"][a_slot]
        input_ = nodes[b]["inputs"][b_slot]
        assert input_["link"] == index and index in output["links"]
        assert output["type"] == input_["type"] == kind
    kinds = [n["type"] for n in nodes.values()]
    assert kinds.count("UNETLoader") == kinds.count("RandomNoise") == 1
    assert not any("LoRA" in n or "Relay" in n for n in kinds)
    assert nodes[6]["widgets_values"] == [2]
    assert source(9, "sampler") == [6, 0] and source(9, "sigmas") == [6, 1]
    assert source(9, "latent_image") == [5, 1] and source(8, "conditioning") == [5, 0]
    if filename.startswith("01"):
        assert kinds.count("SamplerCustomAdvanced") == 1
        return
    assert kinds.count("SamplerCustomAdvanced") == 2
    assert source(13, "samples") == [9, 1] and source(13, "model") == [12, 0]
    assert source(14, "upscaled") == [13, 0] and source(14, "stage") == [5, 2]
    assert source(15, "conditioning") == [14, 0] and source(16, "latent_image") == [14, 1]
    assert source(16, "noise") == source(9, "noise") == [7, 0]
    assert source(16, "sigmas") == [6, 2] and source(16, "sampler") == [6, 0]
    assert source(17, "av_latent") == [16, 0] and source(18, "audio") == [17, 1]
    if filename.startswith("03"):
        assert source(5, "ref_images.ref_image_1") == [20, 0]
    if filename.startswith("04"):
        assert source(5, "first_frame") == [19, 0] and source(5, "ref_images.ref_image_0") == [20, 0]
