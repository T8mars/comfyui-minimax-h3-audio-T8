"""Render an existing receipt or owned runtime matrix; never load a model."""

import argparse
import importlib
import json
from pathlib import Path

from h3_cold_warm_baseline import digest, package, write_new


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="A timing receipt JSON or the completed matrix evidence directory")
    p.add_argument("output", type=Path, help="Fresh report directory")
    options = p.parse_args()
    source = options.input.resolve()
    output = options.output.resolve()
    reports = importlib.import_module(package() + ".acceleration_diagnostics")
    if source.is_dir():
        matrix = importlib.import_module(package() + ".acceleration_diagnostics_report")
        identity = json.loads((source / "complete.json").read_text(encoding="utf-8"))
        if identity.get("case_count") != 6 or digest(source / "request.json") != identity.get("request_sha256"):
            raise ValueError("Matrix controller did not certify completed inputs")
        cases = [source / policy / (part + ".json") for policy in matrix.POLICIES
                 for part in ("cold", "warm-cache-off", "warm-cache-on")]
        receipts = {f"{path.parent.name} / {path.stem}": json.loads(path.read_text(encoding="utf-8"))
                    for path in cases}
        result = matrix.build_runtime_matrix(receipts)
        page = matrix.matrix_html(result)
    else:
        cases = [source]
        result = reports.parse_runtime_diagnostics(source.read_text(encoding="utf-8"))
        page = reports.as_html({source.stem: result})
    output.mkdir(parents=True, exist_ok=False)
    result["source_receipts"] = [{"file": str(path), "sha256": digest(path)} for path in cases]
    write_new(output / "report.json", result)
    (output / "report.html").write_text(page, encoding="utf-8")
    assert json.loads((output / "report.json").read_text(encoding="utf-8"))["schema"] == result["schema"]
    assert "<h1>H3 运行诊断</h1>" in (output / "report.html").read_text(encoding="utf-8")
    print(output / "report.html")


if __name__ == "__main__":
    main()
