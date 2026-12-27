"""The successor cannot be used to bless other samplers or changed T21 inputs."""
from copy import deepcopy
import json
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("t21_release",ROOT/"tools/sampling_admission_successor.py")
rules = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rules)


@pytest.mark.parametrize("changed",list(rules.T21_SOURCE))
def test_unreviewed_edits_to_each_exact_source_are_rejected(monkeypatch, changed):
    row = rules.read(ROOT)
    original = rules._read
    def read(root,relative,error):
        data = original(root,relative,error)
        return data + b"\n# changed\n" if relative==changed else data
    monkeypatch.setattr(rules,"_read",read)
    with pytest.raises(ValueError,match="source changed"):
        rules.verify_inputs(ROOT,row,None,None)


def test_speed_successor_is_one_to_one_and_does_not_modify_history():
    row = rules.read(ROOT)
    old = dict(zip(rules.KEYS,rules.T21_SPEED_PARENT))
    prior = deepcopy(row["previous_sites"])
    baseline = json.loads((ROOT / "tests/fixtures/modular_new_sampling_baseline_v13.json").read_text("utf8"))
    restarts = [r for r in baseline["sites"] if r["path"] == "h3_t8/detail_sampling_advanced.py"
                and r["symbol"] == "setup_rectified_flow_restart_sampling.sampler_function"]
    assert len(restarts) == 2
    result = rules.effective_sites(row, prior + [old] + restarts)
    moved = [r for r in result if r["symbol"] == "_restart_function.sampler_function"]
    assert moved == [dict(r, symbol="_restart_function.sampler_function") for r in restarts]
    for bad in (restarts[:1], restarts * 2, [restarts[0], dict(restarts[1], call_sha256="0" * 64)]):
        with pytest.raises(ValueError, match="restart Euler"):
            rules.effective_sites(row, prior + [old] + bad)
    assert len([x for x in result if x["call_sha256"]==rules.T21_SPEED_CALL]) == 1
    assert rules.key(old)==rules.T21_SPEED_PARENT
    assert prior == row["previous_sites"]
    for other in ([],[old,old],[dict(old,call_sha256="0"*64)]):
        with pytest.raises(ValueError,match="previous SPEED"):
            rules.effective_sites(row,prior+other)
    with pytest.raises(ValueError,match="module"):
        rules.layout_hash(row,"speed_advanced.py","f"*64)
    pair = row["replacements"][rules.T21_DELIVERY]
    pair["current"]="d"*64
    with pytest.raises(ValueError,match="previous delivery"):
        rules.current_source(row,rules.T21_DELIVERY,pair["previous"])
