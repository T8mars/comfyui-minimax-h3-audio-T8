"""The published Tela canvas and API example must keep the same 6+2 wiring."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_tela_everworld_refine_example():
    canvas = ROOT / "examples/workflows/112-everworld-omni/05_Tela_Turbo_6plus2.json"
    api = ROOT / "tests/fixtures/api/tela_everworld_turbo_6plus2_api.json"
    graph = json.loads(canvas.read_bytes())
    prompt = json.loads(api.read_bytes())
    nodes = {n["id"]: n for n in graph["nodes"] if n["type"] != "MarkdownNote"}
    assert {str(i): n["type"] for i, n in nodes.items()} == {
        key: item["class_type"] for key, item in prompt.items()
    }
    for link, src, slot, dst, port, kind in graph["links"]:
        output = nodes[src]["outputs"][slot]
        target = nodes[dst]["inputs"][port]
        assert link in output["links"] and link == target["link"]
        assert kind == output["type"] == target["type"]
        assert prompt[str(dst)]["inputs"][target["name"]] == [str(src), slot]

    video = prompt["4"]["inputs"]
    schedule = prompt["3"]["inputs"]
    refine = prompt["7"]["inputs"]
    assert video["backend"] == "tela_local" and "loras" not in video
    assert video["reference_image"] == ["1", 0]
    assert video["options"] == ["8", 0] and prompt["8"]["inputs"]["options"] == ["7", 0]
    assert refine["options"] == ["3", 0] and prompt["5"]["inputs"]["video"] == ["4", 0]
    assert nodes[4]["widgets_values"][:6] == [
        video[k] for k in ("backend", "prompt", "model", "width", "height", "frames")
    ]
    assert nodes[3]["widgets_values"][:3] == [
        schedule["sampler"], schedule["shift"], schedule["knots"]
    ]
    assert video["steps"] == 0 and video["cfg"] == 1
    assert schedule["shift"] == "" and schedule["sampler"] == "lcm"
    assert [float(x) for x in schedule["knots"].split(",")] == [
        1, 0.972972973, 0.923076923, 0.8, 0.571428571, 0.333333333, 0
    ]
    assert nodes[7]["widgets_values"][:8] == [
        refine[k] for k in ("mode", "upscaler", "target_width", "target_height",
                            "stage2_sampler", "split", "denoise", "refine_steps")
    ]
    assert refine["mode"] == "refine" and refine["refine_steps"] == 2
    assert refine["stage2_sampler"] == "lcm" and refine["denoise"] == 0.571428571
    assert (refine["target_width"], refine["target_height"]) == (1120, 640)


def test_direct_canvas_and_api_examples():
    base = ROOT / "examples/workflows/112-everworld-omni"
    api = ROOT / "tests/fixtures/api"
    ids = set()
    for lora, audio, filename, fixture in (
        (False, False, "06_Tela_Direct_6plus2.json", "tela_everworld_direct_6plus2.json"),
        (True, False, "07_Tela_Direct_LoRA_6plus2.json", "tela_everworld_direct_lora_6plus2.json"),
        (False, True, "08_Tela_Drive_Audio_6plus2.json", "tela_everworld_drive_audio_6plus2.json"),
    ):
        graph = json.loads((base / filename).read_bytes())
        prompt = json.loads((api / fixture).read_bytes())
        assert graph["id"] not in ids
        ids.add(graph["id"])
        nodes = {n["id"]: n for n in graph["nodes"] if n["type"] != "MarkdownNote"}
        assert {str(i): n["type"] for i, n in nodes.items()} == {
            key: item["class_type"] for key, item in prompt.items()
        }
        for link, src, slot, dst, port, kind in graph["links"]:
            out = nodes[src]["outputs"][slot]
            inp = nodes[dst]["inputs"][port]
            assert link in out["links"] and link == inp["link"]
            assert kind == inp["type"] == out["type"]
            assert prompt[str(dst)]["inputs"][inp["name"]] == [str(src), slot]
        video = prompt["4"]["inputs"]
        opts = prompt["7"]["inputs"]
        assert video["reference_image"] == ["1", 0]
        assert "refs" not in video
        if audio:
            assert nodes[9]["type"] == "LoadAudio"
            assert nodes[9]["widgets_values"][0] == prompt["9"]["inputs"]["audio"]
            assert nodes[1]["widgets_values"][0] == prompt["1"]["inputs"]["image"]
            assert video["ref_audios.ref_audio_0"] == ["9", 0]
            assert not any(k.startswith(("ref_images.", "ref_video")) for k in video)
            assert video["frames"] == nodes[4]["widgets_values"][5] == 124
            assert video["audio"] == nodes[4]["widgets_values"][10] == "forced"
            assert video["prompt"] == nodes[4]["widgets_values"][1]
            assert "<Audio 1>" in video["prompt"] and "<Picture 1>" in video["prompt"]
            assert video["backend"] == "tela_local" and prompt["5"]["inputs"]["video"] == ["4", 0]
        else:
            assert video["ref_images.ref_image_0"] == ["9", 0]
        assert video["unet_name"] == nodes[4]["widgets_values"][-1]
        assert (video["width"], video["height"], video["steps"]) == (896, 512, 0)
        assert len(prompt["3"]["inputs"]["knots"].split(",")) == 7
        assert opts["mode"] == "refine" and opts["refine_steps"] == 2
        assert (opts["size_mode"], opts["scale"]) == ("scale", 1.3)
        assert nodes[7]["widgets_values"][-3:] == ["scale", 1.3, opts["model_name"]]
        assert ("loras" in video) == lora
        if lora:
            assert video["loras"] == ["2", 0]
            assert prompt["2"]["inputs"]["lora_name"] == nodes[2]["widgets_values"][-1]
