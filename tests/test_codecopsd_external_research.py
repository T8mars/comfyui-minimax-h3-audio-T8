"""Guard two opt-in external graphs without installing the third-party nodes."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "examples/workflows/104-codecopsd-external"


def test_external_workflows_keep_the_actual_dependency_explicit():
    files = sorted(DIRECTORY.glob("*.json"))
    assert len(files) == 2
    for f in files:
        raw = f.read_text(encoding="utf-8")
        wf = json.loads(raw)
        assert "T8Private" not in raw
        assert "arm" not in wf.get("extra", {})
        ids = {n["id"] for n in wf["nodes"]}
        assert len(ids) == len(wf["nodes"])
        for _, origin, _, target, _, _ in wf["links"]:
            assert {origin, target} <= ids
        types = [n["type"] for n in wf["nodes"]]
        assert types.count("LoadImage") == types.count("LoadVideo") == 1
        assert "MiniMaxH3SafeAVSaveT8Advanced" in types
        assert types.count("MiniMaxH3AnyFlow2FullSetupEXPT8") == 1
        uses_external = "CodecOPSD" in f.stem
        assert ("CodecOPSDH3Reference" in types) == uses_external
        assert ("MiniMaxH3ReferenceToVideo" in types) != uses_external


def test_external_research_stays_out_of_registry_runtime_archive():
    assert "examples/workflows/104-codecopsd-external/" in (ROOT / ".comfyignore").read_text(encoding="utf-8").splitlines()
    doc = (ROOT / "docs/H3_CODECOPSD_RESEARCH.md").read_text(encoding="utf-8")
    assert "工作流文件不提供或启动该环境" in doc and "人工成片验收仍待" in doc
