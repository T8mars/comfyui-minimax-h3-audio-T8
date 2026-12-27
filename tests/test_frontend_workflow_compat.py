from __future__ import annotations

import asyncio
import csv
import hashlib
from copy import deepcopy
import json
from pathlib import Path
import re

import pytest

from h3_audio_t8_pkg.nodes import comfy_entrypoint
from tools.api_to_frontend_workflow import convert
from tools.repair_frontend_workflow_order import node_needs_repair, repair_workflow
from tools.workflow_installed_index import catalogue_rows


def test_catalogue_covers_installed_categories_and_classifies_every_json():
    root = Path(__file__).resolve().parents[1] / "examples" / "workflows"
    catalogue = (root / "README.md").read_text("utf8")
    rows = catalogue_rows(catalogue)
    categories = {path.name for path in root.iterdir() if path.is_dir() and any(path.rglob("*.json"))}
    assert set(rows) == categories
    for name in categories:
        assert (root / name / "README.md").is_file()
        assert f"[{name}]({name}/README.md)" in catalogue
    for path in root.rglob("*.json"):
        data = json.loads(path.read_bytes())
        assert isinstance(data, dict) and data, path
        if path.name in {"plain-prompt-index.json", "index.json"}:
            assert data["schema"] and "nodes" not in data, path
        elif "nodes" in data:
            assert isinstance(data["nodes"], list) and data["nodes"], path
            assert isinstance(data["links"], list), path
        else:
            assert all(isinstance(item, dict) and item["class_type"] and isinstance(item["inputs"], dict)
                       for item in data.values()), path


def test_historical_publication_paths_and_dated_examples_are_preserved():
    root = Path(__file__).resolve().parents[1] / "examples" / "workflows"
    paths = sorted(root.rglob("*.json"))
    categories = sorted(path for path in root.iterdir() if path.is_dir())
    publication_name = re.compile(r"^\d{4}-\d{2}-\d{2}_.+\.json$")
    # Later split graphs, short filenames and the ordinary-prompt index
    # are additions, not date-prefixed copies of the original publication.
    index = json.loads((root / "plain-prompt-index.json").read_bytes())
    ordinary = {root.parents[1] / row["ordinary"] for row in index["rows"]}
    assert len(ordinary) == index["source_count"] and ordinary.issubset(paths)
    assert sorted(root.glob("*.json")) == [root / "plain-prompt-index.json"]
    # Released Topaz FI and the wired upscale->FI graph must survive the
    # SelfLift and the dual T8 memory-loop integration; older totals predate
    # these append-only workflows.
    assert {path.name for path in (root / "31-topaz").glob("*.json")} == {
        "2026-09-11_H3_Topaz_Environment_EXP.json",
        "2026-09-11_H3_Topaz_Video_EXP.json",
        "2026-09-14_H3_Topaz_Frame_Interpolation_EXP.json",
        "2026-09-14_H3_Topaz_Upscale_Then_Interpolation_EXP.json",
    }
    assert {path.name for path in (root / "29-dlss-fi").glob("*.json")} == {
        "2026-09-10_H3_DLSS_FI_File_2x_EXP.json"
    }
    assert {path.name for path in (root / "28-progressive-sampling").glob("*.json")} == {
        f"2026-09-09_H3_Progressive_{task}_6plus2_EXP.json" for task in ("T2VA", "I2VA")
    }
    assert {path.name for path in (root / "33-selflift-taomate").glob("*.json") if path not in ordinary} == {
        "2026-09-14_H3_SelfLift_I2VA_Core_Sage_4plus4_EXP.json",
        "2026-09-14_H3_SelfLift_I2VA_EAV_4plus4_EXP.json",
        "2026-09-14_H3_SelfLift_I2VA_Guide_Mean_4plus4_EXP.json",
        "2026-09-14_H3_SelfLift_I2VA_KJ_FFN_TST_EAV_Relay_4plus4_EXP.json",
        "2026-09-14_H3_SelfLift_I2VA_KJ_Relay_Two_Segment_8s_EXP.json",
        "2026-09-14_H3_SelfLift_I2VA_Sol_4plus4_EXP.json",
        "2026-09-14_H3_SelfLift_I2VA_TST_4plus4_EXP.json",
        "2026-09-14_H3_TaoMate_T2VA_3step_EXP.json",
        "2026-09-14_H3_TaoMate_T2VA_4step_EXP.json",
    }
    assert {path.name for path in paths if path.name.startswith("2026-09-08_H3_OpenVDN_")} == {
        f"2026-09-08_H3_OpenVDN_{task}_{backend}_TwoPass_EXP.json"
        for task in ("T2VA", "I2VA") for backend in ("vdn", "native_h3")
    }
    assert [path.name for path in categories if re.match(r"^[0-3]\d-", path.name)] == [
        "01-basic-generation",
        "02-audio-control",
        "03-image-video-edit",
        "04-long-video",
        "05-speech-dialogue",
        "06-face-refine",
        "07-motion-detail",
        "08-multi-keyframe",
        "09-hybrid-model",
        "10-speed",
        "11-studio-production",
        "12-system-memory",
        "13-latent-upscale",
        "14-prompt-relay",
        "15-sla-attention",
        "16-raven-streaming",
        "17-skin-finish",
        "18-audio-refine",
        "19-pdd-acceleration",
        "20-core-compatibility",
        "21-community-advanced",
        "22-sol-engine-h3-super",
        "23-flashvsr",
        "24-mv-lipsync",
        "25-dlss-nr",
        "26-h3-world",
        "27-video-outpaint",
        "28-progressive-sampling",
        "29-dlss-fi",
        "30-trt-vae",
        "31-topaz",
        "32-prepared-generation",
        "33-selflift-taomate",
        "34-fasth3-v2",
        "34-semantic-bridge",
        "35-h3-ltx-latent",
        "36-avatar-voice",
        "37-meridian",
        "38-diagnostics-preview",
        "39-director-console",
    ]
    assert (root / "README.md").is_file()
    assert all((category / "README.md").is_file() for category in categories)
    exceptions = {
        "FastH3_V2_Dense_Relay_Dual_4plus4_8s_EXP.json",
        "FastH3_V2_Dense_Sol_Audio_Protected_73f_EXP.json",
        "FastH3_V2_Official_Comfy_Template_124f_EXP.json",
        "FastH3_V2_Trained_VSA_73f_h1c1_EXP.json",
        "FastH3_V2_Trained_VSA_73f_h4c2_EXP.json",
        "FastH3_V2_Trained_VSA_Dual_4plus4_Resume_8s_EXP.json",
        "H3_to_LTX_Standard_LATENT_EXP.json",
    }
    # 291 published paths (8b7408e), including non-dated FastH3 V2 in
    # 10-speed. Keep the old names independently of newer 34-* copies.
    historical = {path.relative_to(root.parents[1]).as_posix() for path in paths
                  if path.parent.parent == root and re.match(r"^[0-3]\d-", path.parent.name)
                  and publication_name.fullmatch(path.name) and path.name[:10] <= "2026-09-22"}
    for name in exceptions:
        folder = "10-speed" if name.startswith("FastH3") else "35-h3-ltx-latent"
        assert (root / folder / name).is_file()
        historical.add(f"examples/workflows/{folder}/{name}")
    late = "examples/workflows/58-hypervae-2x/2026-09-27_H3_HyperVAE_2x_Same_Latent_5s_Compare_EXP.json"
    assert (root.parents[1] / late).is_file()
    historical.add(late)
    assert len(historical) == 291
    assert hashlib.sha256("\n".join(sorted(historical)).encode()).hexdigest() == (
        "b1fc58344c8b835c146fb64e4fede75743420eb229ad51852f3f1f04244439ab")
    # The remaining two long names in the 293-item snapshot were shortened
    # for Windows. Match the published bytes, not a substring of the name.
    with (root / "filename-map.tsv").open(encoding="utf8", newline="") as stream:
        aliases = [row for row in csv.DictReader(stream, delimiter="\t")
                   if row["old_path"].startswith("examples/workflows/04-long-video/2026-09-11_")]
    assert len(aliases) == 2
    for row in aliases:
        assert publication_name.fullmatch(Path(row["old_path"]).name)
        assert hashlib.sha256((root.parents[1] / row["new_path"]).read_bytes()).hexdigest() == row["sha256"]


def test_skin_finish_workflow_is_importable_documented_and_source_safe():
    root = Path(__file__).resolve().parents[1]
    path = (
        root
        / "examples"
        / "workflows"
        / "17-skin-finish"
        / "2026-08-24_H3_Skin_Finish_External_Mask_Advanced_EXP.json"
    )
    workflow = json.loads(path.read_text(encoding="utf-8"))
    nodes = {node["id"]: node for node in workflow["nodes"]}
    types = [node["type"] for node in workflow["nodes"]]
    assert workflow["version"] == 0.4
    assert workflow["last_node_id"] == max(nodes)
    assert workflow["last_link_id"] == max(link[0] for link in workflow["links"])
    assert types.count("MiniMaxH3SkinFinishT8") == 1
    assert types.count("MiniMaxH3SkinFinishAdvancedT8") == 1
    assert types.count("MiniMaxH3SkinFinishPreviewAuditT8Advanced") == 1
    assert types.count("MarkdownNote") == 5
    assert types.count("PreviewImage") == 7
    advanced = next(node for node in workflow["nodes"] if node["type"] == "MiniMaxH3SkinFinishAdvancedT8")
    preview = next(
        node
        for node in workflow["nodes"]
        if node["type"] == "MiniMaxH3SkinFinishPreviewAuditT8Advanced"
    )
    assert advanced["widgets_values"][:9] == [
        "external_exact",
        "subtle",
        0.35,
        0.9,
        0.35,
        0.0,
        "candidate_only",
        False,
        True,
    ]
    assert preview["widgets_values"] == ["", 0, 0.5, False]
    notes = "\n".join(
        node["widgets_values"][0]
        for node in workflow["nodes"]
        if node["type"] == "MarkdownNote"
    )
    for required in ("ABSTAIN", "AUDIO", "124", "Face Refine Plan", "accept_candidate"):
        assert required in notes


def test_skin_finish_semantic_workflow_is_importable_pinned_and_source_safe():
    root = Path(__file__).resolve().parents[1]
    path = (
        root
        / "examples"
        / "workflows"
        / "17-skin-finish"
        / "2026-08-24_H3_Skin_Finish_Semantic_Mask_Advanced_EXP.json"
    )
    workflow = json.loads(path.read_text(encoding="utf-8"))
    nodes = {node["id"]: node for node in workflow["nodes"]}
    types = [node["type"] for node in workflow["nodes"]]
    assert workflow["version"] == 0.4
    assert workflow["last_node_id"] == max(nodes)
    assert workflow["last_link_id"] == max(link[0] for link in workflow["links"])
    assert types.count("MiniMaxH3FaceRefinePlanT8Advanced") == 1
    assert types.count("MiniMaxH3SkinFinishSemanticMaskT8Advanced") == 1
    assert types.count("MiniMaxH3SkinFinishAdvancedT8") == 1
    assert types.count("MiniMaxH3SkinFinishTextureGuardT8Advanced") == 1
    assert types.count("MarkdownNote") == 5
    assert types.count("PreviewImage") == 6
    parser = next(
        node
        for node in workflow["nodes"]
        if node["type"] == "MiniMaxH3SkinFinishSemanticMaskT8Advanced"
    )
    advanced = next(
        node
        for node in workflow["nodes"]
        if node["type"] == "MiniMaxH3SkinFinishAdvancedT8"
    )
    guard = next(
        node
        for node in workflow["nodes"]
        if node["type"] == "MiniMaxH3SkinFinishTextureGuardT8Advanced"
    )
    assert parser["widgets_values"] == [
        "facexlib_parsenet_v0.2.2_pinned",
        False,
        1.45,
        0.35,
        0.55,
        3,
        0.0005,
        0.25,
        6,
    ]
    assert advanced["widgets_values"][:9] == [
        "external_exact",
        "subtle",
        0.35,
        0.9,
        0.35,
        0.0,
        "candidate_only",
        False,
        True,
    ]
    assert guard["widgets_values"][-1] is False
    notes = "\n".join(
        node["widgets_values"][0]
        for node in workflow["nodes"]
        if node["type"] == "MarkdownNote"
    )
    for required in (
        "parsing_parsenet.pth",
        "3d558d8d",
        "weights_only=True",
        "ABSTAIN",
        "五点关键点",
        "AUDIO",
    ):
        assert required in notes


def test_skin_finish_texture_guard_workflow_is_importable_and_source_safe():
    root = Path(__file__).resolve().parents[1]
    path = (
        root
        / "examples"
        / "workflows"
        / "17-skin-finish"
        / "2026-08-24_H3_Skin_Finish_Texture_Guard_Advanced_EXP.json"
    )
    workflow = json.loads(path.read_text(encoding="utf-8"))
    nodes = {node["id"]: node for node in workflow["nodes"]}
    types = [node["type"] for node in workflow["nodes"]]
    assert workflow["version"] == 0.4
    assert workflow["last_node_id"] == max(nodes)
    assert workflow["last_link_id"] == max(link[0] for link in workflow["links"])
    assert types.count("MiniMaxH3SkinFinishAdvancedT8") == 1
    assert types.count("MiniMaxH3SkinFinishTextureGuardT8Advanced") == 1
    assert types.count("MarkdownNote") == 5
    assert types.count("PreviewImage") == 4
    guard = next(
        node
        for node in workflow["nodes"]
        if node["type"] == "MiniMaxH3SkinFinishTextureGuardT8Advanced"
    )
    assert guard["widgets_values"] == [
        0.10,
        0.94,
        0.06,
        0.78,
        0.003,
        0.0005,
        1.0 / 255.0,
        1,
        4,
        False,
    ]
    notes = "\n".join(
        node["widgets_values"][0]
        for node in workflow["nodes"]
        if node["type"] == "MarkdownNote"
    )
    for required in (
        "minimum_texture_ratio",
        "maximum_new_clipped_fraction",
        "HDR",
        "AUDIO",
        "semantic parser",
    ):
        assert required in notes


def test_skin_finish_frequency_split_workflow_is_importable_and_source_safe():
    root = Path(__file__).resolve().parents[1]
    path = (
        root
        / "examples"
        / "workflows"
        / "17-skin-finish"
        / "2026-08-25_H3_Skin_Finish_Frequency_Split_Advanced_EXP.json"
    )
    workflow = json.loads(path.read_text(encoding="utf-8"))
    nodes = {node["id"]: node for node in workflow["nodes"]}
    types = [node["type"] for node in workflow["nodes"]]
    assert workflow["version"] == 0.4
    assert workflow["last_node_id"] == max(nodes)
    assert workflow["last_link_id"] == max(link[0] for link in workflow["links"])
    assert types.count("MiniMaxH3SkinFinishAdvancedT8") == 1
    assert types.count("MiniMaxH3SkinFinishFrequencySplitT8Advanced") == 1
    assert types.count("MiniMaxH3SkinFinishTextureGuardT8Advanced") == 1
    assert types.count("MarkdownNote") == 6
    assert types.count("PreviewImage") == 5
    split = next(
        node
        for node in workflow["nodes"]
        if node["type"] == "MiniMaxH3SkinFinishFrequencySplitT8Advanced"
    )
    guard = next(
        node
        for node in workflow["nodes"]
        if node["type"] == "MiniMaxH3SkinFinishTextureGuardT8Advanced"
    )
    assert split["widgets_values"] == [
        1.0,
        1.0,
        1.0,
        32,
        0.0001,
        0.50,
        0.0005,
        1.0 / 255.0,
        4,
        False,
    ]
    assert guard["widgets_values"][-1] is False
    notes = "\n".join(
        node["widgets_values"][0]
        for node in workflow["nodes"]
        if node["type"] == "MarkdownNote"
    )
    for required in (
        "候选低频 + 来源高频",
        "separation_radius_percent",
        "来源模糊时仍然模糊",
        "Texture Guard",
        "AUDIO",
        "HDR",
        "accept",
    ):
        assert required in notes


def test_prompt_relay_long_video_workflow_has_absolute_window_and_safe_model_order():
    root = Path(__file__).resolve().parents[1]
    path = (
        root
        / "examples"
        / "workflows"
        / "04-long-video"
        / "2026-08-20_H3_Prompt_Relay_Long_Video_Turbo8_Advanced_EXP.json"
    )
    workflow = json.loads(path.read_text(encoding="utf-8"))
    nodes = {node["id"]: node for node in workflow["nodes"]}
    by_type = {node["type"]: node for node in workflow["nodes"]}
    assert workflow["version"] == 0.4
    assert workflow["last_node_id"] == max(nodes)
    assert workflow["last_link_id"] == max(link[0] for link in workflow["links"])
    assert sum(node["type"] == "MarkdownNote" for node in nodes.values()) == 3

    plan = by_type["MiniMaxH3PromptRelayPlanT8Advanced"]
    window = by_type["MiniMaxH3PromptRelayLongVideoPlanT8Advanced"]
    conditioning = by_type["MiniMaxH3PromptRelayLongVideoConditioningT8Advanced"]
    lora = by_type["LoraLoaderBypassModelOnly"]
    sampler = by_type["MiniMaxH3DualClockSamplerT8"]
    unet = by_type["UNETLoader"]

    links = {link[0]: link for link in workflow["links"]}

    def source_for_input(node, name):
        item = next(value for value in node["inputs"] if value["name"] == name)
        link = links[item["link"]]
        return nodes[link[1]], link[2]

    assert source_for_input(window, "prompt_relay_plan") == (plan, 0)
    assert source_for_input(conditioning, "prompt_relay_plan") == (window, 0)
    assert source_for_input(conditioning, "model") == (unet, 0)
    assert source_for_input(lora, "model") == (conditioning, 0)
    assert source_for_input(sampler, "model") == (lora, 0)
    assert lora["widgets_values"] == [
        "minimax_h3_fl2v_turbo_4step_v0.1_comfyui_alpha8-T8-convert.safetensors",
        1.0,
    ]
    assert sampler["widgets_values"][:3] == [8, 12.0, 3.0]
    assert "video_only_paper" == workflow["extra"]["t8_prompt_relay_long_video"][
        "default_route"
    ]

    for link_id, source, output_slot, target, input_slot, link_type in workflow["links"]:
        assert nodes[target]["inputs"][input_slot]["link"] == link_id
        assert link_id in (nodes[source]["outputs"][output_slot].get("links") or [])
        assert nodes[source]["outputs"][output_slot]["type"] == link_type
        assert nodes[target]["inputs"][input_slot]["type"] == link_type


def _plugin_object_info() -> dict:
    extension = comfy_entrypoint()
    classes = asyncio.run(extension.get_node_list())
    result = {}
    for node_class in classes:
        info = node_class.define_schema().get_v1_info(node_class)
        result[info.name] = json.loads(json.dumps(info.__dict__))
    return result


def test_repair_restores_widget_names_values_and_link_slots():
    object_info = {
        "Source": {
            "input": {"required": {}},
            "output": ["INT"],
            "output_name": ["value"],
        },
        "Target": {
            "input": {
                "required": {
                    "text": ["STRING", {"default": ""}],
                    "width": ["INT", {"default": 1344}],
                    "mode": [["native", "lock"], {"default": "native"}],
                },
                "optional": {"image": ["IMAGE", {}]},
            },
            "output": [],
            "output_name": [],
        },
    }
    workflow = {
        "nodes": [
            {
                "id": 1,
                "type": "Source",
                "inputs": [],
                "outputs": [{"name": "value", "type": "INT", "links": [1]}],
                "widgets_values": [],
            },
            {
                "id": 2,
                "type": "Target",
                "inputs": [
                    {"name": "mode", "type": "COMBO", "widget": {"name": "mode"}, "link": None},
                    {"name": "text", "type": "STRING", "widget": {"name": "text"}, "link": None},
                    {"name": "width", "type": "INT", "link": 1},
                ],
                "outputs": [],
                "widgets_values": ["native", "prompt"],
            },
        ],
        "links": [[1, 1, 0, 2, 2, "INT"]],
    }
    result = repair_workflow(workflow, object_info)
    assert result == {"repaired": ["2:Target"], "skipped": []}
    target = workflow["nodes"][1]
    assert [item["name"] for item in target["inputs"]] == ["width", "image"]
    assert target["widgets_values"] == ["prompt", 1344, "native"]
    assert workflow["links"][0][4:] == [0, "INT"]
    frozen = deepcopy(workflow)
    assert repair_workflow(workflow, object_info) == {"repaired": [], "skipped": []}
    assert workflow == frozen


def test_api_converter_uses_schema_order_not_prompt_dictionary_order():
    prompt = {
        "1": {
            "class_type": "Target",
            "inputs": {"mode": "native", "width": 640, "text": "hello"},
        }
    }
    object_info = {
        "Target": {
            "input": {
                "required": {
                    "text": ["STRING", {"default": ""}],
                    "width": ["INT", {"default": 1344}],
                    "mode": [["native", "lock"], {"default": "native"}],
                }
            },
            "output": [],
            "output_name": [],
            "display_name": "Target",
        }
    }
    workflow = convert(prompt, object_info, "schema order")
    node = workflow["nodes"][0]
    assert node["inputs"] == []
    assert node["widgets_values"] == ["hello", 640, "native"]


def test_api_converter_keeps_full_slots_before_a_later_optional_link():
    prompt = {
        "1": {"class_type": "Source", "inputs": {}},
        "2": {
            "class_type": "Target",
            "inputs": {"text": "hello", "late_image": ["1", 0]},
        },
    }
    object_info = {
        "Source": {
            "input": {"required": {}},
            "output": ["IMAGE"],
            "output_name": ["image"],
            "display_name": "Source",
        },
        "Target": {
            "input": {
                "required": {"text": ["STRING", {"default": ""}]},
                "optional": {
                    "early_mask": ["MASK", {}],
                    "late_image": ["IMAGE", {}],
                },
            },
            "output": [],
            "output_name": [],
            "display_name": "Target",
        },
    }
    workflow = convert(prompt, object_info, "full optional slots")
    target = next(node for node in workflow["nodes"] if node["type"] == "Target")
    assert [item["name"] for item in target["inputs"]] == ["early_mask", "late_image"]
    assert target["inputs"][1]["link"] == 1
    assert workflow["links"] == [[1, 1, 0, 2, 1, "IMAGE"]]


def test_api_converter_serializes_format_selected_dynamic_widgets():
    prompt = {
        "1": {
            "class_type": "DynamicFormatNode",
            "inputs": {
                "images": ["2", 0],
                "format": "video/h264-mp4",
                "pix_fmt": "yuv420p",
                "crf": 19,
                "save_metadata": True,
                "trim_to_audio": False,
            },
        },
        "2": {"class_type": "ImageSource", "inputs": {}},
    }
    object_info = {
        "DynamicFormatNode": {
            "input": {
                "required": {
                    "images": ["IMAGE"],
                    "format": [
                        ["video/h264-mp4"],
                        {
                            "formats": {
                                "video/h264-mp4": [
                                    ["pix_fmt", ["yuv420p", "yuv420p10le"]],
                                    ["crf", "INT", {"default": 19}],
                                    ["save_metadata", "BOOLEAN", {"default": True}],
                                    ["trim_to_audio", "BOOLEAN", {"default": False}],
                                ]
                            }
                        },
                    ],
                }
            },
            "output": [],
            "output_name": [],
        },
        "ImageSource": {
            "input": {"required": {}},
            "output": ["IMAGE"],
            "output_name": ["image"],
        },
    }

    workflow = convert(prompt, object_info, "dynamic format")
    node = next(item for item in workflow["nodes"] if item["type"] == "DynamicFormatNode")
    assert [item["name"] for item in node["inputs"]] == ["images"]
    assert node["widgets_values"] == [
        "video/h264-mp4",
        "yuv420p",
        19,
        True,
        False,
    ]


def test_autogrow_repair_does_not_cross_match_overlapping_prefixes():
    object_info = {
        "Target": {
            "input": {
                "required": {},
                "optional": {
                    "ref_videos": [
                        "COMFY_AUTOGROW_V3",
                        {
                            "template": {
                                "input": {"required": {"ref_video": ["IMAGE", {}]}},
                                "prefix": "ref_video_",
                            }
                        },
                    ],
                    "ref_video_audios": [
                        "COMFY_AUTOGROW_V3",
                        {
                            "template": {
                                "input": {"required": {"ref_video_audio": ["AUDIO", {}]}},
                                "prefix": "ref_video_audio_",
                            }
                        },
                    ],
                },
            },
            "output": [],
            "output_name": [],
        }
    }
    workflow = {
        "nodes": [
            {
                "id": 1,
                "type": "Target",
                "inputs": [
                    {
                        "name": "ref_videos.ref_video_0",
                        "type": "IMAGE",
                        "link": 1,
                    },
                    {
                        "name": "ref_video_audios.ref_video_audio_0",
                        "type": "AUDIO",
                        "link": 2,
                    },
                ],
                "outputs": [],
                "widgets_values": [],
            }
        ],
        "links": [],
    }

    frozen = deepcopy(workflow)
    assert repair_workflow(workflow, object_info) == {"repaired": [], "skipped": []}
    assert workflow == frozen


def _named_connections(graph):
    nodes = {n["id"]: n for n in graph["nodes"]}
    assert len(nodes) == len(graph["nodes"])
    result = {}
    for link_id, source, out_slot, dest, in_slot, _ in graph["links"]:
        assert link_id not in result and out_slot >= 0 and in_slot >= 0
        socket = nodes[dest]["inputs"][in_slot]
        assert socket["link"] == link_id
        result[link_id] = (source, out_slot, dest, socket["name"])
    return result


def test_all_t8_frontend_workflows_normalize_losslessly_to_current_schema_order():
    # Old and new frontends do not serialize the same widget sockets. Check
    # both the *saved* named links and their strict-import projection. Never
    # replace approved graphs with the output of a compatibility tool.
    root = Path(__file__).resolve().parents[1] / "examples" / "workflows"
    object_info = _plugin_object_info()
    for path in sorted(root.rglob("*.json")):
        workflow = json.loads(path.read_bytes())
        if not isinstance(workflow, dict) or not isinstance(workflow.get("nodes"), list):
            continue
        before = _named_connections(workflow)
        values = {n["id"]: n.get("widgets_values") for n in workflow["nodes"]}
        report = repair_workflow(workflow, object_info)
        assert not report["skipped"], (path, report["skipped"])
        assert before == _named_connections(workflow), path
        for node in workflow["nodes"]:
            info = object_info.get(node.get("type"))
            if info is not None:
                assert not node_needs_repair(node, info), (path, node["id"])
            assert node.get("widgets_values") == values[node["id"]], (path, node["id"])
            assert all("widget" not in item or item.get("link") is not None
                       for item in node.get("inputs", [])), (path, node["id"])
        assert repair_workflow(workflow, object_info) == {"repaired": [], "skipped": []}, path


def test_linked_size_widgets_do_not_consume_the_prompt_and_shift_values():
    info = {"Target": {"input": {"required": {
        "prompt": ["STRING", {}], "width": ["INT", {}], "height": ["INT", {}],
        "length": ["INT", {}], "source": ["IMAGE", {}],
    }}}}
    values = ["a long prompt", 1056, 608, 124]
    node = {"type": "Target", "id": 5, "widgets_values": list(values), "inputs": [
        {"name": "source", "type": "IMAGE", "link": 4},
        *[{"name": name, "type": "INT", "widget": {"name": name}, "link": link}
          for link, name in enumerate(("width", "height", "length"), 1)],
    ]}
    graph = {"nodes": [node], "links": [
        [1, 1, 0, 5, 1, "INT"], [2, 2, 0, 5, 2, "INT"], [3, 3, 0, 5, 3, "INT"],
        [4, 4, 0, 5, 0, "IMAGE"]
    ]}
    before = _named_connections(graph)
    assert repair_workflow(graph, info) == {"repaired": ["5:Target"], "skipped": []}
    assert node["widgets_values"] == values
    assert _named_connections(graph) == before
    assert [link[4] for link in graph["links"]] == [0, 1, 2, 3]


def test_ambiguous_socket_names_do_not_trigger_partial_repair_or_normalization():
    info = {"Target": {"input": {"required": {"prompt": ["STRING", {}]}}}}
    node = {"type": "Target", "id": 1, "widgets_values": ["original"], "inputs": [
        {"name": "prompt", "type": "STRING", "widget": {"name": "other"}, "link": None},
    ]}
    graph = {"nodes": [node], "links": []}
    before = deepcopy(graph)
    report = repair_workflow(graph, info)
    assert report["skipped"] and not report["repaired"]
    assert graph == before


@pytest.mark.parametrize("names,values", [
    (["prompt", "width"], ["original"]),
    (["prompt", "width", "future_option"], ["original", 512, True]),
])
def test_truncated_or_newer_widget_layout_is_left_for_review(names, values):
    info = {"Target": {"input": {"required": {"prompt": ["STRING", {}], "width": ["INT", {}]}}}}
    graph = {"nodes": [{"type": "Target", "id": 1, "widgets_values": values, "inputs": [
        {"name": name, "widget": {"name": name}, "link": None} for name in names
    ]}], "links": []}
    before = deepcopy(graph)
    report = repair_workflow(graph, info)
    assert report["skipped"] and not report["repaired"]
    assert graph == before


def test_file_repair_preserves_earlier_backups_and_concurrent_or_failed_writes(tmp_path, monkeypatch):
    from tools import repair_frontend_workflow_order as repair
    path = tmp_path / "画布.json"
    backup = tmp_path / "backups" / path.name
    source, fresh = b'{"original":true}', b'{"fixed":true}'
    path.write_bytes(source)
    repair._replace_workflow(path, source, fresh, backup)
    assert path.read_bytes() == fresh and backup.read_bytes() == source
    with pytest.raises(FileExistsError):
        repair._replace_workflow(path, fresh, b"{}", backup)
    with pytest.raises(RuntimeError, match="changed during repair"):
        repair._replace_workflow(path, source, b"{}", None)

    def fail_replace(*args):
        raise OSError("file is in use")

    monkeypatch.setattr(repair.os, "replace", fail_replace)
    with pytest.raises(OSError, match="in use"):
        repair._replace_workflow(path, fresh, b"{}", None)
    assert path.read_bytes() == fresh and backup.read_bytes() == source
    assert not list(tmp_path.glob("*.tmp"))


def test_formal_chunked_workflow_repair_keeps_prompt_and_widget_values():
    root = Path(__file__).resolve().parents[1] / "examples" / "workflows" / "13-latent-upscale"
    cases = (
        ("2026-09-17_H3_NonPDD_Standard_4plus4_Chunked_EXP.json", 13, 896, 448, "One continuous"),
        ("2026-09-17_H3_Chunked_4plus4_接线修正版（低显存双分块双采样）.json", 13, 896, 448, "女人对着镜头说话"),
    )
    for filename, node_id, width, height, prompt_start in cases:
        workflow = json.loads((root / filename).read_text(encoding="utf-8"))
        node = next(item for item in workflow["nodes"] if item["id"] == node_id)
        values = node["widgets_values"]
        assert len(values) == 13
        assert values[0].startswith(prompt_start)
        assert values[1:4] == [width, height, 192]
    h16 = json.loads((root / "2026-09-20_H3_H16_3_Chunked_PASS2_I2VA_Advanced_EXP.json").read_text(encoding="utf-8"))
    sampler = next(item for item in h16["nodes"] if item["id"] == 19)
    assert sampler["widgets_values"] == ["guarded_overlap_exp", 34, 17, 0.999, "refined_exp"]


def test_frontend_workflow_links_are_reciprocal_and_target_current_slots():
    root = Path(__file__).resolve().parents[1] / "examples" / "workflows"
    failures = []
    for path in sorted(root.rglob("*.json")):
        workflow = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(workflow, dict) or not isinstance(workflow.get("nodes"), list):
            continue
        nodes = {node["id"]: node for node in workflow["nodes"]}
        for link in workflow.get("links", []):
            link_id, source_id, source_slot, target_id, target_slot, link_type = link
            source = nodes[source_id]
            target = nodes[target_id]
            if source_slot >= len(source.get("outputs", [])):
                failures.append(f"{path.relative_to(root)}:link{link_id}:source slot")
                continue
            if link_id not in (source["outputs"][source_slot].get("links") or []):
                failures.append(f"{path.relative_to(root)}:link{link_id}:source backlink")
            if target_slot >= len(target.get("inputs", [])):
                failures.append(f"{path.relative_to(root)}:link{link_id}:target slot")
                continue
            if target["inputs"][target_slot].get("link") != link_id:
                failures.append(f"{path.relative_to(root)}:link{link_id}:target backlink")
            source_type = source["outputs"][source_slot].get("type")
            target_type = target["inputs"][target_slot].get("type")
            accepted_target_types = {
                item.strip() for item in str(target_type).split(",") if item.strip()
            }
            if "*" not in {source_type, target_type, link_type} and not (
                # Both source-type and target-union encodings are used by
                # native saves. Neither permits an incompatible source.
                link_type in (source_type, target_type) and source_type in accepted_target_types
            ):
                failures.append(
                    f"{path.relative_to(root)}:link{link_id}:type "
                    f"{source_type}->{target_type} saved={link_type}"
                )
    assert failures == []
