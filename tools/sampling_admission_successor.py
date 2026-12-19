"""Finite source-admission successor for the reviewed December development batch.

This guard binds source, existing review history and saved recipe topology. It
does not certify current media quality or restrict user MODEL/LoRA combinations.
"""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from pathlib import Path, PurePosixPath
import json
import re


RECORD = "tests/fixtures/community_20261205_sampling_source.json"
PARENT = "2820d285ce2b563008715a4a04b8b000727f3de7"
# The historical anchors, old/new call identities, eligible file names and
# recipe-anchor names form the review scope; editing file hashes cannot add
# a sampler, grant a site replacement, or change a historical ledger.
REVIEW_SCOPE_SHA = "e3c2ea5abf70f7dc5af48342a35c55a4a60e1c1f06ef17399dc1aec3d332f283"
KEYS = ("path", "symbol", "callee", "call_sha256")

# v1.111.0 / 4b3ea34: this is the VAE posterior of the input video,
# not an additional H3 sampler. Bind the encoder, the actual Turbo
# schedule, and the postprocessing route, including calls outside discover().
MOBACK_VAE = "h3_t8/moback_vendor/moback_core/models/vae.py"
MOBACK_POSTERIOR = {
    "path": MOBACK_VAE, "symbol": "encode_vae_video", "callee": "posterior.sample",
    "call_sha256": "30a48c241cadfce551ce8716b338d6a8db19f21b48d7461e5a0f62a34ff5701b",
}
MOBACK_SOURCES = {
    "h3_t8/moback_vendor/moback_core/ops/_triton.py": "c4b181b6d225cd436ef066fdb611c466ea4912074d8a7ff76e2e65c3f7c28e25",
    MOBACK_VAE: "17793dd83dfa5c46299607672a59837d6ae8464640e9e7348982b7d5125ab257",
    "h3_t8/moback_vendor/moback_core/sampler.py": "1bdb3f1ff1ca3b5f09b74d51b47d49d9da537f76fc9ca40ce939a0b4a4347640",
    "h3_t8/moback_vendor/runtime.py": "3a35bd0092fe3be2ce2e20111e4046bc4b8820062a471ecc4e56147a1c98a9c6",
    "h3_t8/moback.py": "adc8a9b21db12c3290876b2337f9bcc052ab6efb3eeb6e6cf543291fc8ada746",
    "h3_t8/nodes_moback.py": "89d3c1039a9ee03c97762c8692eae3b16cd99005ae4d6361be20e3106891ceec",
}


def key(row):
    return tuple(row[k] for k in KEYS)


def _hex(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)


def scope_digest(row):
    payload = {
        "history": row["history"], "layouts": row["layouts"],
        "previous_sites": row["previous_sites"], "reviewed_sites": row["reviewed_sites"],
        "previous_sources": {n: m["previous"] for n, m in row["replacements"].items()},
        "input_paths": sorted(row["additional_inputs"]), "native_proofs": row["native_proofs"],
        "dwd_canvas": row["dwd_canvas"],
    }
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def _read(root, relative, error):
    path = PurePosixPath(relative)
    target = root / relative
    if (path.is_absolute() or ".." in path.parts or "\\" in relative or ":" in relative
            or target.is_symlink() or not target.resolve().is_relative_to(root) or not target.is_file()):
        raise ValueError(error + ": " + relative)
    return target.read_bytes()


def read(root):
    root = Path(root).resolve()
    path = root / RECORD
    if not path.exists() and not path.is_symlink():
        return None
    row = json.loads(_read(root, RECORD, "Invalid community admission record"))
    required = {"schema", "baseline_commit", "human_quality_accepted", "history", "layouts",
                "previous_sites", "reviewed_sites", "replacements", "additional_inputs",
                "native_proofs", "dwd_canvas", "scope"}
    if (not isinstance(row, dict) or set(row) != required
            or row["schema"] != "t8.community-20261205.sampling-source.v1"
            or row["baseline_commit"] != PARENT or row["human_quality_accepted"] is not False):
        raise ValueError("Invalid bounded community source review")
    if (not isinstance(row["scope"], str) or not row["scope"]
            or scope_digest(row) != REVIEW_SCOPE_SHA):
        raise ValueError("Community tracked review scope changed")
    for pair in row["replacements"].values():
        if (set(pair) != {"previous", "current"} or pair["previous"] == pair["current"]
                or not all(_hex(x) for x in pair.values())):
            raise ValueError("Invalid community terminal source pair")
    if not all(_hex(x) for x in row["additional_inputs"].values()):
        raise ValueError("Invalid community additional source binding")
    return row


def current_source(row, relative, historical):
    updated = row and row["replacements"].get(relative)
    if not updated:
        return historical
    if updated["previous"] != historical:
        raise ValueError("Community review cannot replace a different historical source: " + relative)
    return updated["current"]


def layout_hash(row, basename, historical):
    updated = row and row["layouts"].get(basename)
    if not updated:
        return historical
    if updated["previous"] != historical:
        raise ValueError("Community review cannot replace a different runtime layout: " + basename)
    return updated["current"]


def effective_sites(row, sites):
    if not row:
        return sites
    prior = Counter(map(key, row["previous_sites"]))
    new = Counter(map(key, row["reviewed_sites"]))
    seen = Counter(map(key, sites))
    if (not prior <= seen or any(seen[k] != prior[k] for k in prior)
            or new & seen):
        raise ValueError("Community review cannot replace different sampling identities")
    reviewed = [r for r in sites if key(r) not in prior] + row["reviewed_sites"]
    if any(r["path"] == MOBACK_VAE for r in reviewed):
        raise ValueError("MoBack VAE must not replace a historical sampling identity")
    return [*reviewed, MOBACK_POSTERIOR.copy()]


def verify_inputs(root, row, graph, reaches):
    """Check old metadata and the exact new sources, independent of discovery."""
    if not row:
        return
    root = Path(root).resolve()
    counts = {}
    for names, error in (
        (row["history"], "Community historical fixture changed"),
        ({k: d["current"] for k, d in row["replacements"].items()}, "Community reviewed terminal source changed"),
        (row["additional_inputs"], "Community reviewed input changed"),
        (MOBACK_SOURCES, "MoBack reviewed source changed"),
    ):
        for relative, digest in names.items():
            if sha256(_read(root, relative, error)).hexdigest() != digest:
                raise ValueError(error + ": " + relative)
        counts[error] = len(names)
    for relative, contract in row["dwd_canvas"].items():
        nodes, edges = graph(root, relative)
        setup, sampler, sink = (contract[k] for k in ("setup", "sampler", "sink"))
        core_sampler_types = {
            "KSampler", "KSamplerAdvanced", "SamplerCustom", "SamplerCustomAdvanced",
            "MiniMaxH3PiH3DWDSampleEXPT8",
        }
        # These are the five standalone native Pi-H3 DWD recipes, not the
        # separately hashed, independently staged audio-edit variants.
        if (nodes.get(setup) != "MiniMaxH3PiH3SetupEXPT8"
                or nodes.get(sampler) != "MiniMaxH3PiH3DWDSampleEXPT8"
                or nodes.get(sink) != "SaveVideo"
                or [n for n, kind in nodes.items() if kind in core_sampler_types] != [sampler]
                or not reaches(edges, setup, sampler) or not reaches(edges, sampler, sink)):
            raise ValueError("Community Pi-H3 DWD standalone stage topology changed: " + relative)
    return counts

