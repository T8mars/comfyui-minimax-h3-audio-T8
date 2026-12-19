"""Verify archived schemas plus only explicitly reviewed differences."""
from copy import deepcopy


APPENDED = {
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


def assert_compatible(earlier, later):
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
    expected = APPENDED.get(node_id, {})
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
            if key == "edit_scope":
                assert "default" not in opts, (node_id, key)
        if "optional" not in old["input"]:
            assert not optional, node_id
            del got["input"]["optional"]
        if node_id == "MiniMaxH3LongVideoComposeAcceptedT8":
            assert got["description"] == old["description"] + COMPOSE_DESCRIPTION_SUFFIX
            got["description"] = old["description"]
    assert got == old, node_id
