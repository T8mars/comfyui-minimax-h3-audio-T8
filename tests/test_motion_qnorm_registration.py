"""Compare real registrations with the immutable pre-node commit; check both graph formats."""

import asyncio
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest
import h3_audio_t8_pkg as new
from community_schema_compat import assert_compatible

ROOT = Path(__file__).resolve().parents[1]
PARENT = "dc35b4e2d0b65ba699511d0eff34af23f683ba18"
GRAPHS = ROOT / "examples/workflows/100-motion-qnorm"


def test_all_806_schemas_against_actual_predecessor(tmp_path):
    try:
        raw = subprocess.check_output(
            ["git", "archive", "--format=zip", PARENT], cwd=ROOT, stderr=subprocess.PIPE
        )
    except subprocess.CalledProcessError:
        pytest.skip("No source Git object for the pre-QNorm tree")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        z.extractall(tmp_path)
    key = "qnorm_immutable_prior"
    spec = importlib.util.spec_from_file_location(
        key, tmp_path / "__init__.py", submodule_search_locations=[str(tmp_path)]
    )
    prev = importlib.util.module_from_spec(spec)
    sys.modules[key] = prev
    spec.loader.exec_module(prev)
    a = asyncio.run(prev.comfy_entrypoint().get_node_list())
    b = asyncio.run(new.comfy_entrypoint().get_node_list())
    assert len(a) == 806 and len(b) >= 808
    assert [cls.define_schema().node_id for cls in b[:806]] == [cls.define_schema().node_id for cls in a]
    assert [cls.__name__ for cls in b[806:808]] == ["MiniMaxH3MotionQNormT8", "MiniMaxH3FlashCreativeLoRAT8"]
    for old, actual in zip(a, b):
        assert_compatible(old, actual)


@pytest.mark.parametrize(
    "name,nodes", [("QNorm_Single_EXP", 1), ("QNorm_Pika_6plus3_EXP", 2)]
)
def test_workflow_no_dangling_links_or_stale_api_routes(name, nodes):
    ui = json.loads((GRAPHS / (name + ".json")).read_text("utf8"))
    api = json.loads((GRAPHS / (name + "_API.json")).read_text("utf8"))
    graph = {n["id"]: n for n in ui["nodes"]}
    links = ui["links"]
    assert len(links) == len({edge[0] for edge in links})
    assert {str(k) for k, n in graph.items() if n["type"] != "MarkdownNote"} == set(api)
    for index, src, i, dst, j, t in links:
        assert index in graph[src]["outputs"][i]["links"]
        inp = graph[dst]["inputs"][j]
        assert inp["link"] == index and api[str(dst)]["inputs"][inp["name"]] == [
            str(src),
            i,
        ]
    motion = [
        (k, n) for k, n in api.items() if n["class_type"] == "MiniMaxH3MotionQNormT8"
    ]
    assert len(motion) == nodes
    for k, n in motion:
        assert n["inputs"]["strength"] == graph[int(k)]["widgets_values"][0]
    if nodes == 2:
        assert all(api[k]["inputs"]["task_type"] == "FL2VA" for k in ("8", "22"))
        # The example accepts arbitrary local endpoints: do not prescribe the old demo's costume.
        prompts = [api[k]["inputs"]["prompt"] for k in ("8", "22")]
        assert prompts[0] == prompts[1] and "beige-gold" not in prompts[0].lower()
        for k, prompt in zip((8, 22), prompts):
            node = graph[k]
            assert node["widgets_values"][0] == prompt
            if "widgets_values_named" in node:
                assert node["widgets_values_named"]["prompt"] == prompt
        assert [api[k]["inputs"]["model"] for k in ("10", "26")] == [
            ["37", 0],
            ["38", 0],
        ]
        assert (
            api["25"]["inputs"]["step"] == 3
            and api["21"]["class_type"] == "MiniMaxH3LearnedLatentUpscaleT8Advanced"
        )
