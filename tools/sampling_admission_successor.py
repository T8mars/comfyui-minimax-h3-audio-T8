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
REVIEW_SCOPE_SHA = "7a981544c008d6f06c7a4fcda80f1e00e3fe7f50cadde39edc2a0689c18a5c20"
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
    MOBACK_VAE: "3df252502a9ea9a113c1ae15ecea96e15d48173f38c91c5102698b04ebc884da",
    "h3_t8/moback_vendor/moback_core/sampler.py": "1bdb3f1ff1ca3b5f09b74d51b47d49d9da537f76fc9ca40ce939a0b4a4347640",
    "h3_t8/moback_vendor/runtime.py": "3a35bd0092fe3be2ce2e20111e4046bc4b8820062a471ecc4e56147a1c98a9c6",
    "h3_t8/moback.py": "adc8a9b21db12c3290876b2337f9bcc052ab6efb3eeb6e6cf543291fc8ada746",
    "h3_t8/nodes_moback.py": "ab7db7f8a4efb043074eab9054efc493fabc287d764dcea9af2d3ef0a0cad1b3",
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


# T21: bind the delivery-only buffer lifetime change, the optional SPEED
# callback and the two new helpers. No new site and no media re-acceptance.
T21_DELIVERY = "h3_t8/h3_av_delivery.py"
T21_PARENT = "aca1985bd3bf762e030e733b207cd71d1433dd8b2a9a17de6fe7d50943130a58"
T21_SOURCE = {
    T21_DELIVERY: "0c11d94caab005501dbe8ae9ea4e0f1ded63e38fb6263bfb6d9bde9940f720f1",
    "h3_t8/speed_advanced.py": "b24005d8f0ec44275da2dd0563d9a15d8327a56949db4e11df08b4148fd97cd3",
    "h3_t8/speed_policy.py": "994aad40800ca44cdf02a2edcfc04d74ee48ce63fa944e9ddc71df7f4feea381",
    "h3_t8/speed_references.py": "657d5d94462889ab0bed81c9c58cfe74e0374f42a94548e2c640d39b4b2b7124",
}
T21_SPEED_PARENT = ("h3_t8/speed_advanced.py", "execute_speed_sampling", "guider.sample",
                    "274bf327d728701da1111002d68c6e5680e40d5b1bb377c5f48552bd2803a5dd")
T21_SPEED_CALL = "eb486484df6ce445e2b8f23caab96e4969f51528a4a7b49d699e6146d1dd7ff1"


# The optional external job runner appends seven nodes after the original
# entrypoint. Pin that transition and both transports, not new native samplers.
TELA_PARENT = "5fd1a482effc56f261685fa3f1658c3dc88232bc9de3786b0efbfe39909d4728"
TELA_SOURCE = {
    "__init__.py": "a1ba5355b04f8b890b54e7c07ea512815f2bc63f4b5287c21946a82b23ac0bff",
    "h3_t8/nodes_tela.py": "2cbd4d3ed908d2bf7b046a5a1a3ca3debcfe1f82b65ec1be4c02173ad9206489",
    "h3_t8/tela_client.py": "b59c30d21c877bc680d15748ddc36651478a5403c011b6744c9525993826afab",
    "h3_t8/tela_local.py": "58321e935c5ac57bb5e226b385134238afc0cda6147fcdd65e160db20c94a3a0",
    "h3_t8/tela_media.py": "b6c0c235d08286dd947ea06f8812761d17089688a7913d25a6081f53976e0728",
    "h3_t8/tela_plan.py": "ab5fadd6961b00eaaa0f6f2771a3083d547f29db39a5e427e1a2b44b2438f7c9",
    "h3_t8/tela_resources.py": "672fc9fdf6a0f7db5ea84aa94bcf67af0ff480c7d8144bf7853ada3f01b2f619",
}


def _terminal(relative, current):
    if relative == "__init__.py":
        if current != TELA_PARENT:
            raise ValueError("Tela requires the exact previous T8 entrypoint")
        return TELA_SOURCE[relative]
    if relative != T21_DELIVERY:
        return current
    if current != T21_PARENT:
        raise ValueError("T21 requires the exact previous delivery source")
    return T21_SOURCE[relative]


def current_source(row, relative, historical):
    updated = row and row["replacements"].get(relative)
    if not updated:
        return historical
    if updated["previous"] != historical:
        raise ValueError("Community review cannot replace a different historical source: " + relative)
    return _terminal(relative, updated["current"])


def layout_hash(row, basename, historical):
    if row and basename == "speed_advanced.py":
        if (basename in row["layouts"]
                or historical != "5dd593781c12e69fca3a7552155a63fb5abf3aa6a192b017a43576b16e6e663c"):
            raise ValueError("T21 cannot replace a different SPEED module")
        return "5b81d0f22198704447602caae45c03169b73ca9ad48f8512942d477b6e43d915"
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
    if sum(key(r) == T21_SPEED_PARENT for r in reviewed) != 1:
        raise ValueError("T21 requires exactly the previous SPEED guider call")
    updated = [dict(r, call_sha256=T21_SPEED_CALL) if key(r) == T21_SPEED_PARENT else r for r in reviewed]
    return [*updated, MOBACK_POSTERIOR.copy()]


def verify_inputs(root, row, graph, reaches):
    """Check old metadata and the exact new sources, independent of discovery."""
    if not row:
        return
    root = Path(root).resolve()
    counts = {}
    for names, error in (
        (row["history"], "Community historical fixture changed"),
        ({k: _terminal(k, d["current"]) for k, d in row["replacements"].items()},
         "Community reviewed terminal source changed"),
        (TELA_SOURCE, "Tela entrypoint or external job source changed"),
        (T21_SOURCE, "T21 sampling or delivery source changed"),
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
