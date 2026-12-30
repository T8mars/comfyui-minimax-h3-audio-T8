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
    "h3_t8/nodes_tela.py": "6576630e1d8cda955eeb6dbb992de864697d2a97e55a148ed583c9dddcde0fb6",
    "h3_t8/tela_client.py": "6e34e4529a3004697aa02b981218a2e6abc30a52917a3fb357688fb9d3b17c5c",
    "h3_t8/tela_local.py": "b7925aa3bfbfcd8de26e54f1e0b17e6fce9cf93218cacd311a955214d3d0b387",
    "h3_t8/tela_media.py": "42b34c01fa1dfa9687b2e1b52c57cfb1c9cea39f25631f685e84c0e9fbb1bd49",
    "h3_t8/tela_plan.py": "f3a7a88d4b4a14ef903502caef6b8d9b0dbeb4713540249a30f8a6d98d759a41",
    "h3_t8/tela_resources.py": "f305769eb40aa6d322c0149f75ad892938058e23c5ff07bfb1b521c6c0966046",
}


# v1.118.0 appends three recipe/conditioning nodes after Tela. No sampler
# execution site is added: both passes still run in Core SamplerCustomAdvanced.
EVERWORLD_PARENT = "a1ba5355b04f8b890b54e7c07ea512815f2bc63f4b5287c21946a82b23ac0bff"
EVERWORLD_SOURCE = {
    "__init__.py": "bfacfd0707fbbeb747dc4b84db18a3312e6d2d1107c9df7afe56978457c7262e",
    "h3_t8/nodes_everworld.py": "ce1d4f13832d8e1d10c919ee9efebf6673975f548df2549c234ae702793eaa74",
}


# Append one optional KJ H3 MODEL guard. No new sampling site or backend.
SAGE_GUARD_PARENT = "bfacfd0707fbbeb747dc4b84db18a3312e6d2d1107c9df7afe56978457c7262e"
SAGE_GUARD_SOURCE = {
    "__init__.py": "4e99b9526483d70019e0fbe6b4464ed761b940b78360e305d11292ef5c04e083",
    "h3_t8/nodes_sage_long_guard.py": "8d5fd5e721da8346308bec37e4615a97442ac1537ef04abbfbe66d6c23b9a2c4",
}


# Exact v1.117.0 -> v1.117.1 Director transitions. No change to sampling
# sites, accepted-media digests, or any historical review fixture.
DIRECTOR_117 = {
    "h3_t8/director_batch.py": (
        "a144b663464e669c83c0129e37192d02c2e4fcbc781b8597b89b6630d050cf8b",
        "31c2aa015218a7efb5223395e89e759dab820425c8f8d8b2b7d62f36b39be091"),
    "h3_t8/director_outcomes.py": (
        "2580a9749462dae13d941adf9ecf896f3bb3f1c904e077a324390e22a169c726",
        "59c35440d5a75361d49b9e1a5a1a064ead67233b2307d4d9b2b54de873efe266"),
    "h3_t8/director_routes.py": (
        "44cdeb78e7595efafc9a55945931c63e3701e213d61bfec05ab9991cdc375dd5",
        "0ab5f3661da3245e2e1583006d4d281ae18f3056ba92c2bbc52838bb6e2810c9"),
    "tests/test_h27_mask_author_browser.py": (
        "fc828c627821b4558dc3ec0a762e568227c09ef190150437abc80aa2d6762860",
        "07d0ccb15a37e4d6a5b5531393e48201dd62dce0af88bb012bba4ca8d1724cae"),
    "web/director/index.html": (
        "653b3c8ec6b5c3e1164ed28026e364f3c0fd88e93dc319e8f11e698905e079a0",
        "402cf560ceaaecede664ec28a264b2e43085e0464346f9a7416b057162361caa"),
    "web/director/mask_author_ui.mjs": (
        "97a0b51258374b115ea083689f7fa93004fddc3551fe5cc0b74f21d24091edd5",
        "9ba48dca07e1761552436024303f451186a0d2f1447a02a7f28295c4360bb6b0"),
    "web/director/session.mjs": (
        "e0702db4f86f6bd0a557f37f36120153a53a527b9ca4ead809753a1d29363dc8",
        "78f4d148002158996542dccc36bebae77ef3d140c090436e0f9f9608f2be964e"),
    "web/director/workbench.mjs": (
        "9f91115548b333830aae613a3b338a7dee3e989d7b6940beb15c3415045d58df",
        "10a2519337f97a562756b1794b9c67ba8737375326a9aa9a70662f93a42dedaa"),
}


def _terminal(relative, current):
    if relative in DIRECTOR_117:
        before, after = DIRECTOR_117[relative]
        if current != before:
            raise ValueError("Director review requires the exact predecessor: " + relative)
        return after
    if relative == "__init__.py":
        if current != TELA_PARENT:
            raise ValueError("Tela requires the exact previous T8 entrypoint")
        if TELA_SOURCE[relative] != EVERWORLD_PARENT:
            raise ValueError("EverWorld requires the exact Tela entrypoint")
        if EVERWORLD_SOURCE[relative] != SAGE_GUARD_PARENT:
            raise ValueError("Sage Guard requires the exact EverWorld entrypoint")
        return SAGE_GUARD_SOURCE[relative]
    if relative != T21_DELIVERY:
        return current
    if current != T21_PARENT:
        raise ValueError("T21 requires the exact previous delivery source")
    return T21_SOURCE[relative]


# Post-v1.116.0: speech boundaries, split H3 forward, site counts and
# isolated negative tests. Historical sites and media decisions stay frozen.
POST_116_REVIEW = {
    "h3_t8/asr_process_worker.py": (
        "edd1c33ef7380e3781c10ae3dfc251d8e3273c4a71fa8a14a58cae2e26e80fd1",
        "4de2562b8c6212d048f797fc5e74281aad35c35e91a839c7e9b7115e7283fc95"),
    "h3_t8/h3_world_advanced.py": (
        "de8c600f63dbe3f8bfaf6d323819c7bf09fa4f7ee9da505c3cf2f1222a2194de",
        "460948cd058eb069d9dcf42b7271a093de84b49e37f616f738f9f293c911bcc0"),
    "h3_t8/speech_verification.py": (
        "a8833aa698fd955490e2e2e9414a799eb65f8782f932cc6f1dde73d7ac9aca48",
        "d0bdb07d5df61435a02a65743c6b75f861a749ffddeb7edbb662deee614e11df"),
    # Same assertions and media; use the shared isolated UI test server.
    "tests/test_director_captions_browser.py": (
        "cd45a0777603866e8b25c54363bcf1447aeca5e9eefd59304bfbdbf5eceb86a3",
        "7d5e9b36ca0d14168f41f088ecc1f0ff7c18e34c100b6d35516754dfe0f919f4"),
    "tests/test_h09_sampling_admission_ci.py": (
        "78e1dede6c4f24a913f1652b1a7f82aefef9a51bbb8db31cc6954a52e65ae960",
        "b042597c1b25feeb68297dc15e4f1470f5993c3fe7d56879b2f158a00d0a3895"),
    "tests/test_h21_sampling_admission_ci.py": (
        "3215be0b57580d1f36ba1a5ce350426aba8f2e557c4805b4c38ee133e471e6c6",
        "6158d7ddb270bb8a964937df5459037df4f6ff843ee7401eee15eab513664419"),
    "tests/test_h24_sampling_admission_ci.py": (
        "3e4e5109096cafc7d295bd7fe885d9676642145f10479db5213f7e882ed38d7e",
        "c26e2fc853e1d577314e2855425d226602a9ac01afc99294e5483a6397e80b61"),
    "tests/test_h27_sampling_admission_ci.py": (
        "9a62eef9a122a0e5680eb9a8ff857bb31a00f82663f9056999ecbff51fa89fd2",
        "a271443e268a9c689ad8f02abf249acd2ba27479958e614670a149144f8f3000"),
}


def current_source(row, relative, historical):
    if row and relative in POST_116_REVIEW:
        previous, current = POST_116_REVIEW[relative]
        if historical != previous:
            raise ValueError("Post-1.116 review requires the exact predecessor: " + relative)
        return current
    updated = row and row["replacements"].get(relative)
    if not updated:
        return historical
    if updated["previous"] != historical:
        raise ValueError("Community review cannot replace a different historical source: " + relative)
    return _terminal(relative, updated["current"])


def layout_hash(row, basename, historical):
    if row and basename == "detail_sampling_advanced.py":
        if (basename in row["layouts"]
                or historical != "a4b7bf655087604d3eabcfe9378b992891da86760fa2e954b88ba74ceef59fbe"):
            raise ValueError("PASS2 restart requires the exact Detail Mixer predecessor")
        return "1ff1e583959bebe51fb54644bb3a7fcbda343b2d4e43f3c8bf88ca67f711886b"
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
    if basename == "chunked_two_pass_upscale_advanced.py":
        # 1.116 follow-up: repack shape-bound solvers for v1/v2 as well.
        if updated["current"] != "3e4908c42182c944cdf145ec5450f5a1ee3a7ac170d5d2effda995872f07f757":
            raise ValueError("Chunked PASS2 needs the exact preceding layout")
        return "6ec90a350183eb3878b58eb1780b5590315cb7eed97305aa7373250f2bfe1839"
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
    # The two unchanged RF Euler calls moved into a reusable tile factory.
    # Require both exact call identities; never admit another sampler site.
    old = ("h3_t8/detail_sampling_advanced.py", "setup_rectified_flow_restart_sampling.sampler_function",
           "sample_minimax_h3_dual_clock_euler")
    calls = Counter(key(r)[-1] for r in updated if key(r)[:3] == old)
    if calls != Counter((
        "224f31d17a7d83878a6bc336b51304b8cc91b86f8fc1150e4399990f7fa12b1c",
        "334a4c67d7a21547ba623b5485402759b9fdbc4f90f1c9285750c8e32c1504ae",
    )):
        raise ValueError("PASS2 must keep both exact restart Euler calls")
    updated = [dict(r, symbol="_restart_function.sampler_function") if key(r)[:3] == old else r for r in updated]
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
        ({**TELA_SOURCE, **EVERWORLD_SOURCE, **SAGE_GUARD_SOURCE}, "Tela, EverWorld or Sage Guard reviewed source changed"),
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
