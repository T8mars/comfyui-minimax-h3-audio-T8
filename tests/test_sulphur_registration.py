"""Compare against the actual immutable pre-Sulphur release, not a new ledger."""
import asyncio
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest
import h3_audio_t8_pkg as current
from community_schema_compat import assert_compatible

ROOT = Path(__file__).resolve().parents[1]
BASELINE = 'be3a3e9219feb63848b3415f1dd1d1571b812203'


def test_all_804_actual_preceding_release_node_schemas_are_unchanged(tmp_path):
    try:
        raw = subprocess.check_output(['git', 'archive', '--format=zip', BASELINE],
                                      cwd=ROOT, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError:
        pytest.skip('The immutable pre-Sulphur v1.106.3 Git object is unavailable')
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for name in archive.namelist():
            assert not Path(name).is_absolute() and '..' not in Path(name).parts
        archive.extractall(tmp_path)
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


def test_every_preceding_saved_workflow_byte_is_preserved():
    # New examples and documentation are allowed; the actual preceding
    # workflow JSONs must all retain their original bytes and paths.
    changed = subprocess.check_output(['git','diff','--name-only','--no-renames','--diff-filter=MDT',
                                       BASELINE,'--',':(glob)examples/workflows/**/*.json'],cwd=ROOT,text=True)
    assert not changed.splitlines()
