"""Run unchanged historical source tests in their exact v1.108.0 Git archive."""
from __future__ import annotations

import argparse
import io
from pathlib import Path, PurePosixPath
import stat
import subprocess
import sys
import tempfile
import zipfile

PARENT = "2820d285ce2b563008715a4a04b8b000727f3de7"
MODULAR = (
    ("tests/test_h09_sampling_admission_ci.py",),
    ("tests/test_h21_sampling_admission_ci.py",),
    ("tests/test_h24_sampling_admission_ci.py",),
    ("tests/test_h27_sampling_admission_ci.py",),
    ("tools/audit_modular_new_sampling.py", "guard"),
    ("tests/test_core_compat_admission_ci.py",),
    ("tests/test_nov05_sampling_admission_ci.py",),
    ("tests/test_sulphur_sampling_admission_ci.py",),
)
CREATION = (
    ("tests/test_nov12_sampling_admission_ci.py",),
    ("tests/test_nov16_audio_source_ci.py",),
    ("tests/test_nov17_audio_source_ci.py",),
    ("tests/test_release_1106_sampling_admission_ci.py",),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, choices=("modular", "creation", "all"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    suites = {"modular": MODULAR, "creation": CREATION, "all": MODULAR + CREATION}
    try:
        archive = subprocess.check_output(["git", "archive", "--format=zip", PARENT], cwd=root)
    except subprocess.CalledProcessError as exc:
        raise SystemExit("The pinned v1.108.0 source commit is required; use a checkout with history.") from exc
    tmp_parent = Path(tempfile.gettempdir()).resolve()
    with tempfile.TemporaryDirectory(prefix="t8-sampling-history-", dir=tmp_parent) as directory:
        old = Path(directory).resolve()
        if old.parent != tmp_parent:
            raise ValueError("Invalid archive destination")
        with zipfile.ZipFile(io.BytesIO(archive)) as release:
            if release.comment.decode("ascii").strip() != PARENT:
                raise ValueError("Wrong immutable sampling source archive")
            for entry in release.infolist():
                name = entry.filename
                path = PurePosixPath(name)
                if (path.is_absolute() or ".." in path.parts or ":" in name or "\\" in name
                        or stat.S_ISLNK(entry.external_attr >> 16)
                        or not (old / name).resolve().is_relative_to(old)):
                    raise ValueError("Invalid archived path: " + name)
            release.extractall(old)
        results = []
        for argv in suites[args.suite]:
            run = subprocess.run([sys.executable, "-B", *argv], cwd=old)
            results.append(run.returncode)
            print(f"{PARENT[:12]} {' '.join(argv)} -> {run.returncode}", flush=True)
        return int(any(results))


if __name__ == "__main__":
    sys.exit(main())

