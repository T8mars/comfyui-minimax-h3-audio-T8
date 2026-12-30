"""Compare against the actual immutable pre-Sulphur release, not a new ledger."""
import asyncio
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import h3_audio_t8_pkg as current
from community_schema_compat import assert_compatible, extract_baseline

ROOT = Path(__file__).resolve().parents[1]
BASELINE = 'be3a3e9219feb63848b3415f1dd1d1571b812203'


def test_all_804_actual_preceding_release_node_schemas_are_unchanged(tmp_path):
    extract_baseline(ROOT, BASELINE, tmp_path)
    spec = importlib.util.spec_from_file_location('sulphur_previous_release', tmp_path/'__init__.py',
                                                   submodule_search_locations=[str(tmp_path)])
    previous = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = previous
    spec.loader.exec_module(previous)
    old = asyncio.run(previous.comfy_entrypoint().get_node_list())
    actual = asyncio.run(current.comfy_entrypoint().get_node_list())
    assert len(old) == 804 and len(actual) >= 808
    assert actual[807].define_schema().node_id == 'MiniMaxH3FlashCreativeLoRAT8'
    assert [n.define_schema().node_id for n in actual[:804]] == [n.define_schema().node_id for n in old]
    for left, right in zip(old, actual):
        assert_compatible(left, right)


def test_preceding_workflows_preserved_except_reviewed_context_ir_model_id():
    # Issue #35: compare to the immutable predecessor, allowing exactly one
    # model string replacement. Never ignore an entire workflow or node.
    context_ir = "examples/workflows/11-studio-production/2026-08-13_H3_Context_IR_Provider_Advanced.json"
    changed = subprocess.check_output(
        ["git", "diff", "--name-only", "--no-renames", "--diff-filter=MDT",
         BASELINE, "--", ":(glob)examples/workflows/**/*.json"], cwd=ROOT, text=True,
    )
    assert changed.splitlines() == [context_ir]
    old = subprocess.check_output(["git", "show", f"{BASELINE}:{context_ir}"], cwd=ROOT)
    assert old.count(b'"gpt-4.1-mini"') == 1
    assert (ROOT / context_ir).read_bytes() == old.replace(b'"gpt-4.1-mini"', b'"gpt-6-luna"')
