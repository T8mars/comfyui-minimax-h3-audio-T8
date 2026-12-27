"""The delivery-only source transition must not admit other source versions."""
from copy import deepcopy
import hashlib
from pathlib import Path

import pytest

from tools import sampling_admission_successor as review

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", sorted(review.DIRECTOR_117))
def test_reject_an_altered_director_predecessor_or_terminal(name, monkeypatch):
    record = review.read(ROOT)
    before, after = review.DIRECTOR_117[name]
    assert before == record["replacements"][name]["current"]
    assert after == hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    other = deepcopy(record)
    other["replacements"][name]["current"] = "0" * 64
    with pytest.raises(ValueError, match="exact predecessor"):
        review.verify_inputs(ROOT, other, None, None)
    read = review._read

    def changed(root, relative, error):
        code = read(root, relative, error)
        return code + b"\n# drift" if relative == name else code

    monkeypatch.setattr(review, "_read", changed)
    with pytest.raises(ValueError, match="terminal source changed"):
        review.verify_inputs(ROOT, record, None, None)
