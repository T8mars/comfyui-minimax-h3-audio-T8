"""Verify archived schemas plus only explicitly reviewed differences."""
from copy import deepcopy
from pathlib import PurePosixPath, PureWindowsPath
import subprocess
import tempfile
import zipfile

import pytest


def extract_baseline(root, commit, directory):
    """Stream a pinned tree without relying on Git for Windows' deflater.

    An unavailable historical object is normal for shallow checkouts. Once it
    exists, archive errors, mismatched revisions and CRC failures must fail CI.
    """
    if subprocess.run(["git", "cat-file", "-e", commit + "^{commit}"],
                      cwd=root, stderr=subprocess.PIPE).returncode:
        pytest.skip(f"Immutable Git baseline {commit} unavailable in this checkout")
    with tempfile.TemporaryFile(dir=directory.parent) as raw:
        subprocess.run(["git", "archive", "--format=zip", "-0", commit],
                       cwd=root, stdout=raw, check=True)
        raw.seek(0)
        with zipfile.ZipFile(raw) as package:
            assert package.comment == commit.encode("ascii")
            for name in package.namelist():
                path = PureWindowsPath(name)
                assert not path.drive and not path.root and ".." not in path.parts
                assert not PurePosixPath(name).is_absolute()
            package.extractall(directory)


def assert_legacy_class_compatible(old_class, current_class):
    """Preserve positional inputs, outputs and the named OutputTrim extension."""
    assert old_class.define_schema().node_id == current_class.define_schema().node_id
    inputs = current_class.INPUT_TYPES()
    if current_class.define_schema().node_id == "MiniMaxH3OutputTrimT8":
        # Three documented optional tails since the historical snapshots; never
        # drop or reinterpret the original positional inputs.
        optional = inputs["optional"].copy()
        assert list(optional) == ["audio", "frame_count", "source_time_origin_seconds", "audio_boundary_policy"]
        for name, kind, default in (("frame_count", "INT", 0), ("source_time_origin_seconds", "FLOAT", 0.0),
                                    ("audio_boundary_policy", "COMBO", "legacy_duration")):
            actual_kind, opts = optional.pop(name)
            assert actual_kind == kind and opts["advanced"] is True
            assert type(opts["default"]) is type(default) and opts["default"] == default
        inputs = {**inputs, "optional": optional}
    assert old_class.INPUT_TYPES() == inputs
    assert old_class.RETURN_TYPES == current_class.RETURN_TYPES
    assert old_class.RETURN_NAMES == current_class.RETURN_NAMES


APPENDED = {
    "MiniMaxH3VideoOutpaintPrepareT8": {
        "ref_image_1": ("IMAGE", {}), "ref_image_2": ("IMAGE", {}), "ref_image_3": ("IMAGE", {}),
        "reference_megapixels": ("FLOAT", {"min": 0.01, "max": 64, "step": 0.01, "default": 0.4}),
    },
    "MiniMaxH3TAEH3SamplingPreviewEXPT8": {
        "inspection": ("COMBO", {"default": "prefix", "options": ["prefix", "start_middle_end", "seam"]}),
        "seam_frame": ("INT", {"default": 0, "min": 0}),
    },
    "MiniMaxH3StageReuseEXPT8": {
        "selected_artifact": ("STRING", {"default": "", "advanced": True}),
        "selected_sha256": ("STRING", {"default": "", "advanced": True}),
    },
    "MiniMaxH3LongVideoComposeAcceptedT8": {
        "delivery_mode": ("COMBO", {"default": "stream_reencode", "advanced": True,
                                    "options": ["stream_reencode", "resumable_windows"]}),
    },
    "MiniMaxH3ChunkedTwoPassPlanT8Advanced": {
        "retry_cuda_oom": ("BOOLEAN", {"default": False, "advanced": True}),
    },
    "MiniMaxH3SafeAVSaveT8Advanced": {
        "output_mode": ("COMBO", {"default": "legacy", "advanced": True,
                                  "options": ["legacy", "bt709_sdr"]}),
    },
    "MiniMaxH3PromptEditGuiderT8": {
        "edit_scope": ("T8_H3_PROMPT_EDIT_SCOPE", {}),
    },
}

COMPOSE_DESCRIPTION_SUFFIX = (
    " Use resumable_windows to keep verified per-window assets and redeliver without sampling."
)


# Exact old/new pairs, not a blanket exemption for descriptions or defaults.
# The marker-specific entry always supplies an image; plain Relay stays T2VA.
REVIEWED_FIELDS = {
    "MiniMaxH3ContextIRProviderT8Advanced": (
        ("input", "required", "provider_model", 1, "default"), "gpt-4.1-mini", "gpt-6-luna",
    ),
    "MiniMaxH3VisualMarkerRelayConditioningEXPT8": (
        ("input", "required", "task_type", 1, "default"), "T2VA", "auto",
    ),
    "MiniMaxH3AVSigmaTailSubdivisionT8Advanced": (
        ("input", "required", "accept_turbo_schedule_ood", 1, "tooltip"),
        "Required before adding untrained intermediate times to an 8-step Turbo schedule.",
        "Acknowledge experimental Turbo times to suppress the warning. "
        "Only apply_exp with extra steps changes the schedule.",
    ),
    "MiniMaxH3AVSigmaSameNFERedistributionT8Advanced": (
        ("description",),
        "Default-off causal-control schedule. It keeps the exact joint AV model-call "
        "count and endpoints while optionally redistributing existing base-flow times. "
        "Turbo dual-clock validation uses eight steps and requires explicit OOD consent.",
        "Default-off causal-control schedule. It keeps the exact joint AV model-call "
        "count and endpoints while optionally redistributing existing base-flow times. "
        "Turbo uses an eight-step baseline. Unacknowledged experimental times "
        "trigger a warning, not a block.",
    ),
}


# Explicit compatibility deltas between the archived 779-node Pika tree and
# the 804-node predecessor used below. Never strip arbitrary optional fields.
PIKA_APPENDED = {
    "MiniMaxH3OutputTrimT8": {
        "source_time_origin_seconds": ("FLOAT", {"default": 0.0, "advanced": True}),
        "audio_boundary_policy": ("COMBO", {"default": "legacy_duration", "advanced": True,
                                             "options": ["legacy_duration", "absolute_endpoints"]}),
    },
    "MiniMaxH3CreatorRunReceiptT8Advanced": {"stage_result": ("T8_STAGE_RESULT", {})},
}

DESCRIPTION_CHANGES = {
    "MiniMaxH3LoRACompatibilityLoaderT8Advanced": (
        'ng only; filenames and sizes are display-only, with no hash scan or model-file execution gate. Select disa',
        'ng only; file digests invalidate stale cached results, never select or disallow a model. Select disa',
    ),
    "MiniMaxH3TAEH3SamplingPreviewEXPT8": (
        '联到原采样器。预览实际x0的连续开头片段，仅近似观察运动，不是最终',
        '联到原采样器。预览实际x0开头或抽查首中尾、指定接缝，仅近似观察运动，不是最终',
    ),
    "MiniMaxH3OpenRegenerateRecipeEXPT8": (
        '立Sharp时间曲线分支。曲线来源另选作者使用的Re',
        '立Sharp时间曲线分支。也可显式选择仅Sharp线性因子供IC配方使用；此时上游需独立加载真正HyperFlow与IC。曲线来源另选作者使用的Re',
    ),
}


def _check_pika_limits(node_id, old, got):
    removed = {"height": 2160, "width": 3840}
    if node_id == "MiniMaxH3SourceConformEXPT8":
        removed.update(length=4096, source_fps=240.0, start_seconds=86400.0)
        previous = old["input"]["required"]["source_fps"][1]
        current = got["input"]["required"]["source_fps"][1]
        assert (previous["min"], current["min"]) == (0.01, 0.0)
        current["min"] = previous["min"]
    for key, maximum in removed.items():
        opts = got["input"]["required"][key][1]
        assert "max" not in opts and old["input"]["required"][key][1]["max"] == maximum
        opts["max"] = maximum


def assert_compatible(earlier, later, *, pre_pika_dual=False):
    old = earlier.GET_NODE_INFO_V1()
    got = deepcopy(later.GET_NODE_INFO_V1())
    node_id = earlier.define_schema().node_id
    if node_id in REVIEWED_FIELDS:
        path, before, after = REVIEWED_FIELDS[node_id]
        previous, current = old, got
        for key in path[:-1]:
            previous, current = previous[key], current[key]
        assert previous[path[-1]] == before, (node_id, path)
        assert current[path[-1]] == after, (node_id, path)
        current[path[-1]] = before
    if node_id in DESCRIPTION_CHANGES and (pre_pika_dual or node_id != "MiniMaxH3OpenRegenerateRecipeEXPT8"):
        before, after = DESCRIPTION_CHANGES[node_id]
        assert old["description"].count(before) == 1
        assert got["description"] == old["description"].replace(before, after), node_id
        got["description"] = old["description"]
    if pre_pika_dual and node_id in {"MiniMaxH3SourceConformEXPT8", "MiniMaxH3SourceControlMapEXPT8"}:
        _check_pika_limits(node_id, old, got)
    expected = APPENDED.get(node_id, {})
    if pre_pika_dual and node_id in PIKA_APPENDED:
        expected = PIKA_APPENDED[node_id]
    if expected:
        old_optional = old["input"].get("optional", {})
        optional = got["input"]["optional"]
        if "input_order" in got:
            old_order = old.get("input_order", {}).get("optional", [])
            assert got["input_order"]["optional"] == [*old_order, *expected], node_id
            if "optional" in old.get("input_order", {}):
                got["input_order"]["optional"] = old_order
            else:
                del got["input_order"]["optional"]
        for key, (expected_kind, expected_opts) in expected.items():
            assert key not in old_optional, (node_id, key)
            kind, opts = optional.pop(key)
            assert kind == expected_kind, (node_id, key)
            if "default" in expected_opts:
                assert type(opts["default"]) is type(expected_opts["default"]), (node_id, key)
            for option, value in expected_opts.items():
                assert opts.get(option) == value, (node_id, key, option)
            if key in {"edit_scope", "ref_image_1", "ref_image_2", "ref_image_3", "stage_result"}:
                assert "default" not in opts, (node_id, key)
        if "optional" not in old["input"]:
            assert not optional, node_id
            del got["input"]["optional"]
        if node_id == "MiniMaxH3LongVideoComposeAcceptedT8":
            assert got["description"] == old["description"] + COMPOSE_DESCRIPTION_SUFFIX
            got["description"] = old["description"]
    assert got == old, node_id
