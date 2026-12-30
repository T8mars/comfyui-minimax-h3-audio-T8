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
