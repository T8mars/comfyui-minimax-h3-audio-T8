"""Fail closed when new sampler/delegated multi-stage callsites lack split-route admission.

This is an AST/frontend-topology development tripwire, not proof that the
original S01-S29 routes are complete. The baseline freezes existing callsites;
new ones require explicit route, independently wired stage/effect nodes, a
resume graph and actual later runtime evidence. Director graph builders are
fingerprinted as complete AST functions because they construct sampler nodes
dynamically rather than calling sampler.sample() directly.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

if __package__:
    from . import sampling_admission_successor as community
else:
    import sampling_admission_successor as community

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "tests/fixtures/modular_new_sampling_baseline_v13.json"
SCHEMA = "t8.modular-sampling.new-sampling-admission.v1"
SAMPLING_CALLEES = {"sample", "sample_custom", "sample_stage", "sample_low",
                    "sample_high", "run_worker", "_sample_one_segment",
                    "_sample_prepared_segment", "sample_head", "sample_tail", "_native_stage"}
MULTISTAGE = re.compile(r"two.?pass|dual.?model|second.?pass|pass.?2|progressive|restart|multi.?stage|high.?stage", re.I)
DELEGATE = re.compile(r"^(?:sample|run|execute|generate|refine|continue|process)(?:_[a-z0-9_]+)?$")
DIRECTOR_SAMPLER = re.compile(r"sampler|hyperflow.?split|two.?pass|dual.?model", re.I)


def _source_paths(root):
    root = Path(root)
    paths = [*root.glob("*.py"), *(root / "h3_t8").rglob("*.py")]
    for path in sorted(set(paths)):
        if path.stem != "__init__":
            yield path


def _is_director(path, root):
    relative = path.relative_to(root).as_posix().lower()
    name = path.stem.lower()
    return (name == "director" or name.startswith("director_")
            or name.startswith("nodes_director")
            or "/director/" in "/" + relative)


def _director_paths(root):
    yield from (path for path in _source_paths(root) if _is_director(path, Path(root)))


def _functions(tree):
    class Visitor(ast.NodeVisitor):
        scope = ()

        def __init__(self):
            self.values = []

        def _visit(self, node):
            previous = self.scope
            self.scope = (*previous, node.name)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.values.append((".".join(self.scope), node))
            self.generic_visit(node)
            self.scope = previous

        visit_ClassDef = _visit
        visit_FunctionDef = _visit
        visit_AsyncFunctionDef = _visit

    visitor = Visitor()
    visitor.visit(tree)
    return visitor.values


def _own_calls(function):
    class Calls(ast.NodeVisitor):
        def __init__(self):
            self.values = []

        def visit_Call(self, node):
            self.values.append(node)
            self.generic_visit(node)

        # A nested function is a separate candidate with its own symbol.
        def visit_FunctionDef(self, node):
            pass

        visit_AsyncFunctionDef = visit_FunctionDef
        visit_Lambda = visit_FunctionDef

    visitor = Calls()
    for statement in function.body:
        visitor.visit(statement)
    return visitor.values


def _director_graph_builder(function):
    """Find Director functions that create or delegate a sampling graph."""
    for node in ast.walk(function):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if (isinstance(key, ast.Constant) and key.value == "class_type"
                        and isinstance(value, ast.Constant) and isinstance(value.value, str)
                        and DIRECTOR_SAMPLER.search(value.value)):
                    return True
        if isinstance(node, ast.Call):
            simple = ast.unparse(node.func).rsplit(".", 1)[-1]
            if (simple == "add" and node.args
                    and any(isinstance(item, ast.Constant) and isinstance(item.value, str)
                            and DIRECTOR_SAMPLER.search(item.value)
                            for item in ast.walk(node.args[0]))):
                return True
            if re.match(r"^apply_(?:.*(?:two_?pass|hyperflow|sampl)|.*_graph)$", simple, re.I):
                return True
    return False


def discover(root=ROOT):
    root = Path(root).resolve()
    result = []
    for path in _source_paths(root):
        relative = path.relative_to(root).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=relative)
        for symbol, function in _functions(tree):
            multi = bool(MULTISTAGE.search(relative + " " + symbol))
            for call in _own_calls(function):
                callee = ast.unparse(call.func)
                simple = callee.rsplit(".", 1)[-1]
                if simple not in SAMPLING_CALLEES and not (multi and DELEGATE.match(simple)):
                    continue
                signature = hashlib.sha256(ast.dump(call, include_attributes=False).encode()).hexdigest()
                result.append({"path": relative, "symbol": symbol, "callee": callee,
                               "call_sha256": signature})
    for path in _director_paths(root):
        relative = path.relative_to(root).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=relative)
        for symbol, function in _functions(tree):
            if _director_graph_builder(function):
                signature = hashlib.sha256(
                    ast.dump(function, include_attributes=False).encode()).hexdigest()
                result.append({"path": relative, "symbol": symbol,
                               "callee": "<director_graph_builder>", "call_sha256": signature})
    return sorted(result, key=lambda row: (row["path"], row["symbol"], row["callee"], row["call_sha256"]))


def _key(site):
    return (site["path"], site["symbol"], site["callee"], site["call_sha256"])


def reviewed_layout_sites(root, baseline):
    """Preserve v10; qualify absent dormant aliases by exact replacement AST.

    This is a finite reviewed deployment distinction, not discovery/capture
    of a smaller passing baseline. Present aliases remain fully checked.
    Missing actual runtime sources or altered full module AST fail closed.
    """
    root = Path(root).resolve()
    successor = community.read(root)
    path = root / "tests/fixtures/modular_reviewed_runtime_layout_v1.json"
    if not path.is_file():
        return list(baseline["sites"]), []
    review = json.loads(path.read_text(encoding="utf8"))
    if (set(review) != {"schema", "reason", "retired_sites", "replacements"}
            or review["schema"] != "t8.modular-sampling.reviewed-runtime-layout.v1"
            or len(review["retired_sites"]) != 21 or len(review["replacements"]) != 9):
        raise ValueError("Invalid reviewed runtime layout")
    retired = {_key(site) for site in review["retired_sites"]}
    if len(retired) != 21:
        raise ValueError("Duplicate reviewed compatibility site")
    absent = set()
    for name, replacement in review["replacements"].items():
        if Path(name).name != name or not name.endswith(".py"):
            raise ValueError("Layout root alias must be an exact file basename")
        alias = root / name
        if alias.exists():
            if not alias.is_file() or alias.is_symlink():
                raise ValueError("Invalid existing root compatibility alias")
            continue
        if (set(replacement) != {"path", "ast_sha256"}
                or replacement["path"] != "h3_t8/" + name
                or not re.fullmatch(r"[0-9a-f]{64}", replacement["ast_sha256"])):
            raise ValueError("Invalid reviewed replacement module")
        target = root / replacement["path"]
        if not target.is_file() or target.is_symlink():
            raise ValueError("Reviewed actual runtime replacement is missing")
        tree = ast.parse(target.read_text(encoding="utf-8-sig"))
        actual = hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()
        if actual != community.layout_hash(successor, name, replacement["ast_sha256"]):
            raise ValueError("Reviewed actual runtime replacement AST changed: " + name)
        absent.add(name)
    omitted = [site for site in review["retired_sites"] if site["path"] in absent]
    if omitted and not retired <= {_key(site) for site in baseline["sites"]}:
        raise ValueError("Reviewed alias sites must all remain in the declared baseline")
    keys = {_key(site) for site in omitted}
    return [site for site in baseline["sites"] if _key(site) not in keys], omitted


def _workflow_graph(root, relative):
    path = (Path(root).resolve() / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()) or not path.is_file():
        raise ValueError("Admission workflow must be an existing in-project JSON")
    graph = json.loads(path.read_text(encoding="utf8"))
    nodes, links = graph.get("nodes"), graph.get("links")
    if not isinstance(nodes, list) or not isinstance(links, list):
        raise ValueError("Admission requires an importable frontend workflow")
    by_id = {}
    for node in nodes:
        if (not isinstance(node, dict) or type(node.get("id")) is not int
                or not isinstance(node.get("type"), str) or node["id"] in by_id):
            raise ValueError("Admission workflow has malformed or duplicate nodes")
        by_id[node["id"]] = node["type"]
    edges = {node_id: set() for node_id in by_id}
    for link in links:
        if (not isinstance(link, list) or len(link) < 4
                or type(link[1]) is not int or type(link[3]) is not int
                or link[1] not in by_id or link[3] not in by_id):
            raise ValueError("Admission workflow has a malformed or dangling link")
        edges[link[1]].add(link[3])
    return by_id, edges


def reviewed_model_choice_sites(root, sites):
    """One reviewed Director policy delta; keep historical baselines immutable.

    No sampling calls/routes were added. Manual LoRAs retain their order and
    newly opened combinations keep eight steps. Every other AST remains pinned.
    """
    path = Path(root) / "tests/fixtures/model_choice_review_20261019.json"
    if not path.is_file():
        return sites
    review = json.loads(path.read_text(encoding="utf8"))
    old, new = review["previous_site"], review["reviewed_site"]
    expected = ("h3_t8/director_generation.py", "build_director_generation_prompt", "<director_graph_builder>")
    if (review.get("schema") != "t8.model-choice.director-review.v1"
            or _key(old)[:3] != expected or _key(new)[:3] != expected
            or not all(re.fullmatch(r"[0-9a-f]{64}", row["call_sha256"]) for row in (old, new))
            or old == new):
        raise ValueError("Invalid bounded model-choice review")
    return [dict(new) if _key(site) == _key(old) else site for site in sites]


def reviewed_h21_sites(root, sites):
    """Finite human-reviewed release delta; never recapture a passing baseline.

    PTD same-canvas HEAD/TAIL has no invented cold/upscale contract. New source
    identities are admitted only by an explicit per-release ledger, full source
    hashes and saved approved-source workflows. Future/altered calls still fail.
    This is a source tripwire, not universal GPU/effect/performance certification.
    """
    root = Path(root).resolve()
    path = root / 'tests/fixtures/h21_reviewed_sampling_1_102.json'
    if not path.is_file():
        return sites
    review = json.loads(path.read_text(encoding='utf8'))
    required = {'schema', 'previous_sites', 'reviewed_sites', 'files', 'accepted_media_sha256',
                'accepted_video_groups', 'registered_nodes', 'scope', 'unverified'}
    if (set(review) != required or review['schema'] != 't8.h21.reviewed_sampling_release.v1'
            or review['accepted_video_groups'] != 94 or review['registered_nodes'] != 768
            or not review['scope'] or not review['unverified']):
        raise ValueError('Invalid bounded H21 release review')
    previous, selected = review['previous_sites'], review['reviewed_sites']
    if len(previous) != 6 or len(selected) != 9:
        raise ValueError('H21 reviewed site delta differs')
    for rows in (previous, selected):
        if len({_key(row) for row in rows}) != len(rows):
            raise ValueError('Duplicate H21 reviewed sampling identity')
        for row in rows:
            if (set(row) != {'path', 'symbol', 'callee', 'call_sha256'}
                    or not re.fullmatch(r'[0-9a-f]{64}', row['call_sha256'])):
                raise ValueError('Malformed H21 sampling identity')
    if (not isinstance(review['files'], dict) or not review['files']
            or not review['accepted_media_sha256']
            or any(not re.fullmatch(r'[0-9a-f]{64}', value) for value in review['accepted_media_sha256'])):
        raise ValueError('Missing H21 source/media binding')
    h24 = _h24_review(root)
    h27 = _h27_review(root)
    successor = community.read(root)
    for relative, expected in review['files'].items():
        if h24 is not None and relative in h24['previous_files']:
            if h24['previous_files'][relative] != expected:
                raise ValueError('H24 review cannot replace a different H21 source binding')
            expected = h24['files'][relative]
        expected = community.current_source(successor, relative, _h27_expected(h27, relative, expected))
        target = root / relative
        if (Path(relative).is_absolute() or '..' in Path(relative).parts or target.is_symlink()
                or not target.resolve().is_relative_to(root) or not target.is_file()
                or not re.fullmatch(r'[0-9a-f]{64}', expected)
                or hashlib.sha256(target.read_bytes()).hexdigest() != expected):
            raise ValueError('Reviewed H21 source/workflow changed: ' + relative)
    if not {row['path'] for row in selected} <= set(review['files']):
        raise ValueError('H21 sampling module lacks a full source binding')
    old_keys = {_key(row) for row in previous}
    if not old_keys <= {_key(row) for row in sites}:
        raise ValueError('H21 release review cannot relabel a different baseline')
    return [row for row in sites if _key(row) not in old_keys] + selected


def _h24_review(root):
    """Explicit successor identities, not a discovery-based baseline refresh."""
    root = Path(root).resolve()
    path = root / 'tests/fixtures/h24_reviewed_sampling_source.json'
    if not path.is_file():
        return None
    review = json.loads(path.read_text(encoding='utf8'))
    required = {'schema', 'previous_sites', 'reviewed_sites', 'previous_files', 'files',
                'workflow_files', 'accepted_media_sha256', 'human_feedback_sha256',
                'accepted_video_groups', 'registered_nodes', 'scope', 'unverified'}
    if (set(review) != required or review['schema'] != 't8.h24.reviewed_sampling_source.v1'
            or review['accepted_video_groups'] != 3 or review['registered_nodes'] != 774
            or not review['scope'] or not review['unverified']):
        raise ValueError('Invalid bounded H24 source review')
    expected_previous = {'h3_t8/director_generation.py', 'h3_t8/director_hyperflow.py',
                         'h3_t8/director_two_pass.py', 'tests/test_h21_append_registry.py',
                         'tests/test_h21_sampling_admission_ci.py'}
    if set(review['previous_files']) != expected_previous:
        raise ValueError('H24 previous source set differs')
    h21 = json.loads((root / 'tests/fixtures/h21_reviewed_sampling_1_102.json').read_text(encoding='utf8'))
    if any(h21['files'].get(name) != value for name, value in review['previous_files'].items()):
        raise ValueError('H24 review cannot replace a different H21 source binding')
    for rows in (review['previous_sites'], review['reviewed_sites']):
        if len(rows) != 3 or len({_key(row) for row in rows}) != 3:
            raise ValueError('H24 reviewed site delta differs')
        for row in rows:
            if (set(row) != {'path', 'symbol', 'callee', 'call_sha256'}
                    or not re.fullmatch(r'[0-9a-f]{64}', row['call_sha256'])):
                raise ValueError('Malformed H24 sampling identity')
    if ({_key(row)[:3] for row in review['previous_sites']}
            != {_key(row)[:3] for row in review['reviewed_sites']}):
        raise ValueError('H24 review may only replace the three reviewed Director builders')
    if (not set(review['previous_files']) <= set(review['files'])
            or not {row['path'] for row in review['reviewed_sites']} <= set(review['files'])):
        raise ValueError('H24 source binding is incomplete')
    h27 = _h27_review(root)
    successor = community.read(root)
    for relative, expected in review['files'].items():
        expected = community.current_source(successor, relative, _h27_expected(h27, relative, expected))
        target = root / relative
        if (Path(relative).is_absolute() or '..' in Path(relative).parts or target.is_symlink()
                or not target.resolve().is_relative_to(root) or not target.is_file()
                or not re.fullmatch(r'[0-9a-f]{64}', expected)
                or hashlib.sha256(target.read_bytes()).hexdigest() != expected):
            raise ValueError('Reviewed H24 source/workflow changed: ' + relative)
    if (len(review['accepted_media_sha256']) != 6
            or any(not re.fullmatch(r'[0-9a-f]{64}', value) for value in review['accepted_media_sha256'])
            or not re.fullmatch(r'[0-9a-f]{64}', review['human_feedback_sha256'])):
        raise ValueError('H24 human/media binding is incomplete')
    index_name = 'examples/workflows/91-h24-reviewed/index.json'
    if not set(review['workflow_files']) <= set(review['files']) or index_name not in review['workflow_files']:
        raise ValueError('H24 workflow binding is incomplete')
    index = json.loads((root / index_name).read_text(encoding='utf8'))
    if (index['human_feedback_sha256'] != review['human_feedback_sha256']
            or {row['case_id'] for row in index['workflows']} != {'r2-compact', 'r3-loop', 'r4-structure'}
            or {value for row in index['workflows'] for value in row['source_media_sha256']}
               != set(review['accepted_media_sha256'])):
        raise ValueError('H24 reviewed workflows refer to different human media')
    return review


def reviewed_h24_sites(root, sites):
    review = _h24_review(root)
    if review is None:
        return sites
    old_keys = {_key(row) for row in review['previous_sites']}
    if not old_keys <= {_key(row) for row in sites}:
        raise ValueError('H24 source review cannot relabel a different baseline')
    return [row for row in sites if _key(row) not in old_keys] + review['reviewed_sites']


def _h27_expected(review, relative, expected):
    if review is not None and relative in review['previous_files']:
        if review['previous_files'][relative] != expected:
            raise ValueError('H27 review cannot replace a different prior source binding')
        return review['files'][relative]
    return expected


def _pika_review(root, predecessor):
    """Finite append-only registration successor; no H27 media is reaccepted."""
    path = root / 'tests/fixtures/pika_flex_source.json'
    if not path.is_file():
        return predecessor
    review = json.loads(path.read_text(encoding='utf8'))
    changed = {'__init__.py', 'tools/audit_modular_new_sampling.py',
               'tests/test_h21_sampling_admission_ci.py', 'tests/test_h24_sampling_admission_ci.py',
               'tests/test_h27_sampling_admission_ci.py'}
    added = {'h3_t8/pika_flex.py', 'h3_t8/nodes_pika_flex.py'}
    if (set(review) != {'schema', 'previous_files', 'files', 'scope', 'preserved_nodes', 'appended_nodes'}
            or review['schema'] != 't8.pika_flex.source.v1'
            or set(review['previous_files']) != changed or set(review['files']) != changed | added
            or review['preserved_nodes'] != 778
            or review['appended_nodes'] != ['MiniMaxH3PikaFlexSetupEXPT8'] or not review['scope']
            or any(predecessor['files'].get(name) != digest
                   for name, digest in review['previous_files'].items())
            or any(not re.fullmatch(r'[0-9a-f]{64}', digest) for digest in review['files'].values())):
        raise ValueError('Invalid bounded Pika successor or different H27 source binding')
    # The original path/SHA loop checks all successor files. Historical media,
    # workflows and callsites remain bound to the untouched predecessor ledger.
    return {**predecessor, 'files': {**predecessor['files'], **review['files']}}


def _pika_dual_review(root, predecessor):
    """Exact six-step bridge successor; never recapture the historical ledger.

    This local code review binds the seven concrete AST sites, including two
    coordinate conversions. It grants no trained-media/human acceptance and no
    generic EAV/Relay, disk-resume, or future sampler admission.
    """
    path = root / 'tests/fixtures/pika_two_pass_source.json'
    if not path.is_file():
        return predecessor
    review = json.loads(path.read_text(encoding='utf8'))
    changed = {'__init__.py', 'tools/audit_modular_new_sampling.py',
               'tests/test_h21_sampling_admission_ci.py', 'tests/test_h24_sampling_admission_ci.py',
               'tests/test_h27_sampling_admission_ci.py'}
    added = {'h3_t8/pika_two_pass.py', 'h3_t8/nodes_pika_two_pass.py'}
    expected = Counter({
        ('h3_t8/nodes_pika_two_pass.py', 'MiniMaxH3PikaTwoPassSamplerEXPT8.execute', 'sample_pika_two_pass'): 1,
        ('h3_t8/pika_two_pass.py', 'sample_pika_two_pass', 'runtime._native_stage'): 2,
        ('h3_t8/pika_two_pass.py', 'sample_pika_two_pass.low_solver', 'sample_lcm'): 1,
        ('h3_t8/pika_two_pass.py', 'sample_pika_two_pass.low_solver', 'base.process_latent_out'): 1,
        ('h3_t8/pika_two_pass.py', 'sample_pika_two_pass.high_solver', 'sample_lcm'): 1,
        ('h3_t8/pika_two_pass.py', 'sample_pika_two_pass.high_solver', 'base.process_latent_in'): 1,
    })
    required = {'schema', 'previous_files', 'files', 'scope', 'preserved_nodes',
                'appended_nodes', 'reviewed_sites', 'human_quality_accepted'}
    if (set(review) != required or review['schema'] != 't8.pika_two_pass.source.v1'
            or set(review['previous_files']) != changed or set(review['files']) != changed | added
            or review['preserved_nodes'] != 779
            or review['appended_nodes'] != ['MiniMaxH3PikaTwoPassSamplerEXPT8']
            or review['human_quality_accepted'] is not False or not review['scope']
            or any(predecessor['files'].get(name) != digest for name, digest in review['previous_files'].items())
            or any(not re.fullmatch(r'[0-9a-f]{64}', digest) for digest in review['files'].values())
            or any(set(row) != {'path', 'symbol', 'callee', 'call_sha256'}
                   or not re.fullmatch(r'[0-9a-f]{64}', row['call_sha256']) for row in review['reviewed_sites'])
            or Counter((row['path'], row['symbol'], row['callee']) for row in review['reviewed_sites']) != expected
            or len({_key(row) for row in review['reviewed_sites']}) != 7):
        raise ValueError('Invalid bounded Pika two-pass source review')
    return {**predecessor, 'files': {**predecessor['files'], **review['files']},
            'reviewed_sites': [*predecessor['reviewed_sites'], *review['reviewed_sites']]}


def _core_compat_review(root, predecessor):
    """Finite identity-only successor; no sampling site or media relabelling."""
    path = root / 'tests/fixtures/core_compat_20261031_source.json'
    if not path.is_file():
        return predecessor
    review = json.loads(path.read_text(encoding='utf8'))
    changed = {'h3_t8/long_video_dual_identity.py', 'tools/audit_modular_new_sampling.py',
               'tests/test_h21_sampling_admission_ci.py', 'tests/test_h24_sampling_admission_ci.py',
               'tests/test_h27_sampling_admission_ci.py', '.github/workflows/modular-sampling-admission.yml'}
    h24 = json.loads((root / 'tests/fixtures/h24_reviewed_sampling_source.json').read_text(encoding='utf8'))
    prior = {**h24['files'], **predecessor['files']}
    if (set(review) != {'schema', 'previous_files', 'files', 'scope', 'sampling_site_delta',
                       'registered_nodes', 'human_quality_accepted'}
            or review['schema'] != 't8.core_compat.source.v1'
            or set(review['files']) != changed or set(review['previous_files']) != changed
            or review['sampling_site_delta'] != [] or review['registered_nodes'] != 780
            or review['human_quality_accepted'] is not False or not review['scope']
            or any(prior.get(name) != digest for name, digest in review['previous_files'].items())
            or any(not re.fullmatch(r'[0-9a-f]{64}', digest) for digest in review['files'].values())):
        raise ValueError('Invalid bounded Core compatibility source review or different prior source binding')
    identity = 'h3_t8/long_video_dual_identity.py'
    return {**predecessor,
            'previous_files': {**predecessor['previous_files'], identity: review['previous_files'][identity]},
            'files': {**predecessor['files'], **review['files']}}


def _nov05_review(root, predecessor):
    """Bound the reviewed November delta without recapturing older ledgers.

    This is a source-development tripwire, never a runtime MODEL allowlist.
    Three identical reuse call ASTs are distinct control-flow callsites and
    retain their multiplicity. Old H27 media remain attached to old H27 files.
    """
    path = root / 'tests/fixtures/nov05_reviewed_sampling_source.json'
    if not path.is_file():
        return predecessor
    review = json.loads(path.read_text(encoding='utf8'))
    changed = {'__init__.py', 'h3_t8/audio_ops.py', 'h3_t8/director_generation.py',
               'h3_t8/h3_av_delivery.py', 'h3_t8/nodes.py',
               'tests/test_director_generation.py', 'web/director/session.mjs',
               'h3_t8/director_outcomes.py', 'h3_t8/director_sampling_settings.py',
               'h3_t8/h3_world_advanced.py',
               'tools/audit_modular_new_sampling.py',
               'tests/test_h21_sampling_admission_ci.py',
               'tests/test_h24_sampling_admission_ci.py',
               'tests/test_h27_sampling_admission_ci.py',
               '.github/workflows/modular-sampling-admission.yml'}
    required = {'schema', 'baseline_commit', 'previous_files', 'files', 'previous_sites',
                'reviewed_sites', 'workflows_index', 'accepted_media_sha256',
                'human_feedback_sha256', 'preserved_nodes', 'appended_nodes',
                'registered_nodes', 'scope', 'limits'}
    expected = Counter({
        ('h3_t8/director_generation.py', 'build_director_generation_prompt', '<director_graph_builder>'): 1,
        ('h3_t8/modular_sampling/reuse.py', 'sample_or_reuse', 'results.sample_stage'): 3,
        ('h3_t8/nodes_stage_reuse.py', 'MiniMaxH3StageReuseEXPT8.execute', 'sample'): 1,
        ('h3_t8/taomate_hd_runtime.py', 'sample_taomate_hd', 'current.sample'): 1,
    })
    appended = ['MiniMaxH3ProgressivePairedNoiseEXPT8', 'MiniMaxH3StageReuseEXPT8',
                'MiniMaxH3TaoMateHDEXPT8', 'MiniMaxH3NAGEXPT8', 'MiniMaxH3NAGAuditEXPT8',
                'MiniMaxH3LocalSFXCandidatesT8', 'MiniMaxH3RefineEndpointsEXPT8',
                'MiniMaxH3MaskedColorStabilizeEXPT8']
    h24 = json.loads((root / 'tests/fixtures/h24_reviewed_sampling_source.json').read_text(encoding='utf8'))
    prior = {**h24['files'], **predecessor['files']}
    if (set(review) != required or review['schema'] != 't8.nov05.reviewed_sampling_source.v1'
            or review['baseline_commit'] != '3a23f333537d9a715aad7ce79af8d9ec891d9ad8'
            or set(review['previous_files']) != changed
            or not changed <= set(review['files'])
            or any(prior.get(name) != digest
                   for name, digest in review['previous_files'].items())
            or review['preserved_nodes'] != 780 or review['registered_nodes'] != 788
            or review['appended_nodes'] != appended or not review['scope'] or not review['limits']
            or review['workflows_index'] != 'examples/workflows/97-nov09-reviewed/index.json'
            or len(review['previous_sites']) != 1
            or Counter((r['path'], r['symbol'], r['callee']) for r in review['reviewed_sites']) != expected
            or any(set(r) != {'path', 'symbol', 'callee', 'call_sha256'}
                   or not re.fullmatch(r'[0-9a-f]{64}', r['call_sha256'])
                   for r in [*review['previous_sites'], *review['reviewed_sites']])
            or not {_key(r) for r in review['previous_sites']} <= {_key(r) for r in predecessor['reviewed_sites']}
            or not re.fullmatch(r'[0-9a-f]{64}', review['files'].get(review['workflows_index'], ''))):
        raise ValueError('Invalid bounded November source review or different prior source binding')
    index = json.loads((root / review['workflows_index']).read_text(encoding='utf8'))
    rows = index['workflows']
    if (index.get('schema') != 't8.nov09.reviewed-workflows.v1'
            or len(rows) != 11 or index.get('workflow_count') != 11
            or len({r['name'] for r in rows}) != 11
            or {v for r in rows for v in r['source_media_sha256']} != set(review['accepted_media_sha256'])
            or {r['human_feedback_sha256'] for r in rows} != set(review['human_feedback_sha256'])
            or len(set(review['human_feedback_sha256'])) != 3
            or any(not re.fullmatch(r'[0-9a-f]{64}', v)
                   for v in [*review['accepted_media_sha256'], *review['human_feedback_sha256']])
            or any(review['files'].get(r['path']) != r['workflow_sha256']
                   or review['files'].get(r['api_path']) != r['api_sha256']
                   or r.get('sampler_loader_wires_and_parameters_preserved') is not True for r in rows)):
        raise ValueError('November workflows refer to different actual media or saved recipe')
    old = {_key(r) for r in review['previous_sites']}
    previous_files = {**review['previous_files'], **predecessor['previous_files']}
    return {**predecessor, 'previous_files': previous_files,
            'files': {**predecessor['files'], **review['files']},
            'reviewed_sites': [r for r in predecessor['reviewed_sites'] if _key(r) not in old]
                              + review['reviewed_sites']}


def _nov12_review(root, predecessor):
    """Admit only the finite November development delta, without media approval.

    This successor preserves the older accepted workflow/media ledgers. Its
    source tripwire does not certify experimental output quality or arbitrary
    user MODEL combinations, and never becomes a runtime compatibility gate.
    """
    path = root / 'tests/fixtures/nov12_sampling_source.json'
    if not path.is_file():
        return predecessor
    review = json.loads(path.read_text(encoding='utf8'))
    required = {'schema', 'baseline_commit', 'previous_files', 'files',
                'previous_sites', 'reviewed_sites', 'preserved_nodes',
                'registered_nodes', 'appended_nodes', 'preserved_prefix_sha256',
                'human_quality_accepted', 'accepted_media_sha256',
                'human_feedback_sha256', 'scope', 'limits'}
    changed = {'__init__.py', 'h3_t8/director_generation.py',
               'h3_t8/director_hyperflow.py',
               'h3_t8/director_two_pass.py', 'h3_t8/nodes_open_regenerate.py',
               'h3_t8/open_regenerate_recipe.py', 'web/director/session.mjs',
               'h3_t8/director_sampling_settings.py',
               'tools/audit_modular_new_sampling.py',
               'tests/test_h21_sampling_admission_ci.py',
               'tests/test_h24_sampling_admission_ci.py',
               'tests/test_h27_sampling_admission_ci.py'}
    builders = {
        ('h3_t8/director_generation.py', 'build_director_generation_prompt', '<director_graph_builder>'),
        ('h3_t8/director_two_pass.py', 'apply_two_pass_graph', '<director_graph_builder>'),
        ('h3_t8/director_hyperflow.py', 'apply_hyperflow_graph', '<director_graph_builder>')}
    selected = builders | {('h3_t8/prompt_edit_guidance.py', 'PromptEditGuider.sample', 'super().sample')}
    appended = ['MiniMaxH3LatentUpscale2DT8', 'MiniMaxH3PromptEditGuiderT8',
                'MiniMaxH3PromptEditAuditT8', 'MiniMaxH3LoRAWindowT8',
                'MiniMaxH3AttachLoRAWindowsT8', 'MiniMaxH3HyperFlowFlashLoaderT8',
                'MiniMaxH3FlashCheckpointSigmasT8', 'MiniMaxH3DMADRenoiseSetupEXPT8',
                'MiniMaxH3ICRecipeEXPT8', 'MiniMaxH3ICComposeEXPT8',
                'MiniMaxH3FinalAudioAuditEXPT8', 'MiniMaxH3ICSamplerEXPT8',
                'MiniMaxH3AudioPrefixCarryEXPT8', 'MiniMaxH3AudioTailReleaseEXPT8',
                'MiniMaxH3AudioTailAuditEXPT8']
    # HyperFlow's last reviewed builder belongs to H24 and was unchanged by
    # H27/Nov05. The two other builders have later predecessor identities.
    h24 = json.loads((root / 'tests/fixtures/h24_reviewed_sampling_source.json').read_text(encoding='utf8'))
    prior_sites = [*predecessor['reviewed_sites'],
                   *(r for r in h24['reviewed_sites'] if r['path'] == 'h3_t8/director_hyperflow.py')]
    prior_files = {**h24['files'], **predecessor['files']}
    helpers = set('''h3_t8/hyperflow_runtime_advanced.py
        h3_t8/learned_latent_upscale_advanced.py h3_t8/logical_object.py
        h3_t8/environment_audit.py h3_t8/prompt_provider_advanced.py
        web/director/sampling_ui.mjs h3_t8/audio_tail_release.py h3_t8/dmad_renoise.py
        h3_t8/final_audio_audit.py h3_t8/hyperflow_flash_bridge.py
        h3_t8/ic_draft_refine.py h3_t8/latent_upscale_2d.py h3_t8/lora_windows.py
        h3_t8/nodes_audio_tail_release.py h3_t8/nodes_dmad_renoise.py
        h3_t8/nodes_final_audio_audit.py h3_t8/nodes_hyperflow_flash_bridge.py
        h3_t8/nodes_ic_draft_refine.py h3_t8/nodes_latent_upscale_2d.py
        h3_t8/nodes_lora_windows.py h3_t8/nodes_prompt_edit_guidance.py
        h3_t8/prompt_edit_guidance.py h3_t8/vendor/lbh_upscale2d.py
        h3_t8/video_interval_screen.py'''.split())
    if (set(review) != required or review['schema'] != 't8.nov12.sampling_source.v1'
            or review['baseline_commit'] != 'fa3d6c1cbf6342a878d8be91ffedd62cbacbce69'
            or set(review['previous_files']) != changed
            or any(prior_files.get(name) != digest for name, digest in review['previous_files'].items())
            or set(review['files']) != changed | helpers
            or review['preserved_nodes'] != 788 or review['registered_nodes'] != 803
            or review['appended_nodes'] != appended
            or review['preserved_prefix_sha256'] != 'd61591dd715d8c468516273e852881ff8213b0522c80d2021f0b9dc7afbca153'
            or review['human_quality_accepted'] is not False
            or review['accepted_media_sha256'] != [] or review['human_feedback_sha256'] != []
            or not review['scope'] or not review['limits']
            or Counter((r['path'], r['symbol'], r['callee']) for r in review['previous_sites']) != Counter(builders)
            or Counter((r['path'], r['symbol'], r['callee']) for r in review['reviewed_sites']) != Counter(selected)
            or any(set(r) != {'path', 'symbol', 'callee', 'call_sha256'}
                   or not re.fullmatch(r'[0-9a-f]{64}', r['call_sha256'])
                   for r in [*review['previous_sites'], *review['reviewed_sites']])
            or not {_key(r) for r in review['previous_sites']} <= {_key(r) for r in prior_sites}
            or not {r['path'] for r in review['reviewed_sites']} <= set(review['files'])):
        raise ValueError('Invalid bounded Nov12 source review or different prior source binding')
    old = {_key(r) for r in review['previous_sites']}
    # Keep original predecessor bindings when earlier releases check their own
    # history. New source only replaces the selected terminal file digests.
    return {**predecessor,
            'previous_files': {**review['previous_files'], **predecessor['previous_files']},
            'files': {**predecessor['files'], **review['files']},
            'previous_sites': [*predecessor['previous_sites'],
                               *(r for r in review['previous_sites']
                                 if _key(r) not in {_key(p) for p in predecessor['reviewed_sites']})],
            'reviewed_sites': [r for r in predecessor['reviewed_sites'] if _key(r) not in old] + review['reviewed_sites']}


def _nov16_audio_review(root, predecessor):
    """Finite opt-in audio handoff successor; no new sampler site or media approval."""
    path = root / 'tests/fixtures/nov16_audio_handoff_source.json'
    if not path.is_file():
        return predecessor
    review = json.loads(path.read_text(encoding='utf8'))
    changed = {'__init__.py', 'tools/audit_modular_new_sampling.py',
               'tests/test_h21_sampling_admission_ci.py',
               'tests/test_h24_sampling_admission_ci.py',
               'tests/test_h27_sampling_admission_ci.py'}
    helpers = {'h3_t8/two_pass_audio_continuation.py',
               'h3_t8/nodes_two_pass_audio_continuation.py'}
    required = {'schema', 'previous_files', 'files', 'preserved_nodes', 'registered_nodes',
                'appended_nodes', 'reviewed_sites', 'human_quality_accepted', 'scope'}
    selected = {
        ('h3_t8/nodes_two_pass_audio_continuation.py', 'MiniMaxH3TwoPassAudioContinueEXPT8.execute', 'continue_audio'),
        ('h3_t8/two_pass_audio_continuation.py', 'AudioContinuationNoise.generate_noise', 'self.parent.generate_noise')}
    if (set(review) != required or review['schema'] != 't8.nov16.audio_handoff_source.v1'
            or set(review['previous_files']) != changed
            or any(predecessor['files'].get(k) != v for k, v in review['previous_files'].items())
            or set(review['files']) != changed | helpers
            or review['preserved_nodes'] != 803 or review['registered_nodes'] != 804
            or review['appended_nodes'] != ['MiniMaxH3TwoPassAudioContinueEXPT8']
            or Counter((r['path'], r['symbol'], r['callee']) for r in review['reviewed_sites']) != Counter(selected)
            or any(set(r) != {'path', 'symbol', 'callee', 'call_sha256'}
                   or not re.fullmatch(r'[0-9a-f]{64}', r['call_sha256']) for r in review['reviewed_sites'])
            or review['human_quality_accepted'] is not False
            or not review['scope']):
        raise ValueError('Invalid bounded Nov16 audio handoff source review')
    return {**predecessor, 'files': {**predecessor['files'], **review['files']},
            'reviewed_sites': [*predecessor['reviewed_sites'], *review['reviewed_sites']]}


def _nov17_audio_review(root, predecessor):
    """Replace only the reviewed handoff call after the direct-clock repair."""
    path = root / 'tests/fixtures/nov17_audio_clock_source.json'
    if not path.is_file():
        return predecessor
    review = json.loads(path.read_text(encoding='utf8'))
    changed = {'h3_t8/two_pass_audio_continuation.py',
               'h3_t8/nodes_two_pass_audio_continuation.py',
               'tools/audit_modular_new_sampling.py',
               'tests/test_h21_sampling_admission_ci.py',
               'tests/test_h24_sampling_admission_ci.py',
               'tests/test_h27_sampling_admission_ci.py'}
    required = {'schema', 'previous_files', 'files', 'previous_sites',
                'reviewed_sites', 'human_quality_accepted', 'scope'}
    selected = ('h3_t8/nodes_two_pass_audio_continuation.py',
                'MiniMaxH3TwoPassAudioContinueEXPT8.execute', 'continue_audio')
    if (set(review) != required or review['schema'] != 't8.nov17.audio_clock_source.v1'
            or set(review['previous_files']) != changed or set(review['files']) != changed
            or any(predecessor['files'].get(k) != v for k, v in review['previous_files'].items())
            or review['human_quality_accepted'] is not False or not review['scope']):
        raise ValueError('Invalid bounded Nov17 audio clock source review')
    for rows in (review['previous_sites'], review['reviewed_sites']):
        if (len(rows) != 1 or _key(rows[0])[:3] != selected
                or set(rows[0]) != {'path', 'symbol', 'callee', 'call_sha256'}
                or not re.fullmatch(r'[0-9a-f]{64}', rows[0]['call_sha256'])):
            raise ValueError('Invalid bounded Nov17 audio clock callsite')
    old = {_key(r) for r in review['previous_sites']}
    if not old <= {_key(r) for r in predecessor['reviewed_sites']}:
        raise ValueError('Nov17 audio clock cannot replace a different handoff call')
    return {**predecessor, 'files': {**predecessor['files'], **review['files']},
            'reviewed_sites': [*[r for r in predecessor['reviewed_sites'] if _key(r) not in old],
                               *review['reviewed_sites']]}


def _release_1106_review(root, predecessor):
    """Finite CI-only successor; no runtime callsite or media admission changes."""
    path = root / 'tests/fixtures/release_1_106_sampling_source.json'
    if not path.is_file():
        return predecessor
    review = json.loads(path.read_text(encoding='utf8'))
    changed = {'tools/audit_modular_new_sampling.py',
               'tests/test_h09_sampling_admission_ci.py',
               'tests/test_h21_sampling_admission_ci.py',
               'tests/test_h24_sampling_admission_ci.py',
               'tests/test_h27_sampling_admission_ci.py',
               '.github/workflows/modular-sampling-admission.yml'}
    required = {'schema', 'previous_files', 'files', 'runtime_sites_added',
                'registered_nodes', 'human_quality_accepted', 'scope'}
    if (set(review) != required or review['schema'] != 't8.release1106.source.v1'
            or set(review['previous_files']) != changed or set(review['files']) != changed
            or any(predecessor['files'].get(k) != v for k, v in review['previous_files'].items())
            or review['runtime_sites_added'] != 0 or review['registered_nodes'] != 804
            or review['human_quality_accepted'] is not False or not review['scope']):
        raise ValueError('Invalid bounded release1106 CI source review')
    return {**predecessor, 'files': {**predecessor['files'], **review['files']}}


def _sulphur_review(root, predecessor):
    """Bound the optional post-CFG extension without relabelling old media."""
    path = root / 'tests/fixtures/sulphur_corrector_source.json'
    if not path.is_file():
        return predecessor
    review = json.loads(path.read_text(encoding='utf8'))
    changed = {'__init__.py', 'tools/audit_modular_new_sampling.py',
               'tests/test_h21_sampling_admission_ci.py',
               'tests/test_h24_sampling_admission_ci.py',
               'tests/test_h27_sampling_admission_ci.py',
               '.github/workflows/modular-sampling-admission.yml'}
    helpers = {'h3_t8/sulphur_corrector_network.py', 'h3_t8/sulphur_corrector.py',
               'h3_t8/nodes_sulphur_corrector.py',
               'examples/workflows/99-sulphur3/S3_Corrector_T2VA_EXP.json',
               'examples/workflows/99-sulphur3/S3_Corrector_T2VA_EXP_API.json'}
    required = {'schema', 'previous_files', 'files', 'runtime_sites_added',
                'preserved_nodes', 'registered_nodes', 'appended_nodes',
                'human_quality_accepted', 'scope'}
    if (set(review) != required or review['schema'] != 't8.sulphur_corrector.source.v1'
            or set(review['previous_files']) != changed
            or any(predecessor['files'].get(k) != v for k, v in review['previous_files'].items())
            or set(review['files']) != changed | helpers
            or review['runtime_sites_added'] != 0 or review['preserved_nodes'] != 804
            or review['registered_nodes'] != 806
            or review['appended_nodes'] != ['MiniMaxH3CorrectorLoaderT8', 'MiniMaxH3CorrectorApplyT8']
            or review['human_quality_accepted'] is not False or not review['scope']):
        raise ValueError('Invalid bounded Sulphur corrector source review')
    return {**predecessor, 'files': {**predecessor['files'], **review['files']}}


def _sulphur_paths_review(root, predecessor):
    """Allow the loader lookup update without rebinding the sampler ledger."""
    path = root / 'tests/fixtures/sulphur_corrector_paths_source.json'
    if not path.is_file():
        return predecessor
    review = json.loads(path.read_text(encoding='utf8'))
    changed = {'h3_t8/sulphur_corrector.py', 'h3_t8/nodes_sulphur_corrector.py',
               'tools/audit_modular_new_sampling.py', 'tests/test_h21_sampling_admission_ci.py',
               'tests/test_h24_sampling_admission_ci.py', 'tests/test_h27_sampling_admission_ci.py'}
    if (set(review) != {'schema', 'previous_files', 'files'}
            or review['schema'] != 't8.sulphur_corrector.paths_source.v1'
            or set(review['previous_files']) != changed or set(review['files']) != changed
            or any(predecessor['files'].get(k) != v for k, v in review['previous_files'].items())):
        raise ValueError('Invalid bounded Sulphur corrector path update')
    return {**predecessor, 'files': {**predecessor['files'], **review['files']}}


def _motion_qnorm_review(root, predecessor):
    """An optional weight-only node. No new sampler, graph-builder, or exception."""
    path = root / 'tests/fixtures/qnorm_motion_source.json'
    if not path.is_file():
        return predecessor
    row = json.loads(path.read_text(encoding='utf8'))
    updated = {'__init__.py', 'tools/audit_modular_new_sampling.py',
               'tests/test_h21_sampling_admission_ci.py', 'tests/test_h24_sampling_admission_ci.py',
               'tests/test_h27_sampling_admission_ci.py'}
    added = {'h3_t8/qnorm_motion.py', 'h3_t8/nodes_motion_qnorm.py'}
    if (set(row) != {'schema', 'previous_files', 'files'} or row['schema'] != 't8.motion_qnorm.source.v1'
            or set(row['previous_files']) != updated or set(row['files']) != updated | added
            or any(predecessor['files'].get(k) != v for k,v in row['previous_files'].items())):
        raise ValueError('Invalid bounded motion Q-Norm extension source')
    return {**predecessor, 'files': {**predecessor['files'], **row['files']}}


def _h27_review(root):
    """Two explicitly reviewed builder replacements; historical ledgers stay fixed."""
    root = Path(root).resolve()
    path = root / 'tests/fixtures/h27_reviewed_sampling_source.json'
    if not path.is_file():
        return None
    review = json.loads(path.read_text(encoding='utf8'))
    required = {'schema', 'previous_sites', 'reviewed_sites', 'previous_files', 'files',
                'workflow_files', 'accepted_media_sha256', 'human_feedback_sha256',
                'accepted_video_groups', 'registered_nodes', 'scope', 'unverified'}
    if (set(review) != required or review['schema'] != 't8.h27.reviewed_sampling_source.v1'
            or review['accepted_video_groups'] != 7 or review['registered_nodes'] != 778
            or not review['scope'] or not review['unverified']):
        raise ValueError('Invalid bounded H27 source review')
    h21 = json.loads((root / 'tests/fixtures/h21_reviewed_sampling_1_102.json').read_text(encoding='utf8'))
    h24 = json.loads((root / 'tests/fixtures/h24_reviewed_sampling_source.json').read_text(encoding='utf8'))
    prior = {**h21['files'], **h24['files']}
    expected_previous = {'__init__.py', 'h3_t8/director_generation.py', 'h3_t8/director_two_pass.py',
                         'h3_t8/director_project.py', 'h3_t8/director_routes.py', 'h3_t8/timing.py',
                         'tests/test_h21_sampling_admission_ci.py'}
    if (set(review['previous_files']) != expected_previous
            or any(prior.get(name) != value for name, value in review['previous_files'].items())):
        raise ValueError('H27 review cannot replace a different prior source binding')
    expected_builders = {('h3_t8/director_generation.py', 'build_director_generation_prompt', '<director_graph_builder>'),
                         ('h3_t8/director_two_pass.py', 'apply_two_pass_graph', '<director_graph_builder>')}
    for rows in (review['previous_sites'], review['reviewed_sites']):
        if len(rows) != 2 or {_key(row)[:3] for row in rows} != expected_builders:
            raise ValueError('H27 may only replace the two reviewed Director builders')
        if any(set(row) != {'path', 'symbol', 'callee', 'call_sha256'}
               or not re.fullmatch(r'[0-9a-f]{64}', row['call_sha256']) for row in rows):
            raise ValueError('Malformed H27 sampling identity')
    if not {_key(row) for row in review['previous_sites']} <= {_key(row) for row in h24['reviewed_sites']}:
        raise ValueError('H27 cannot relabel different H24 callsites')
    if (not set(review['previous_files']) <= set(review['files'])
            or not set(review['workflow_files']) <= set(review['files'])):
        raise ValueError('H27 source/workflow binding incomplete')
    review = _pika_review(root, review)
    review = _pika_dual_review(root, review)
    review = _core_compat_review(root, review)
    review = _nov05_review(root, review)
    review = _nov12_review(root, review)
    review = _nov16_audio_review(root, review)
    review = _nov17_audio_review(root, review)
    review = _release_1106_review(root, review)
    review = _sulphur_review(root, review)
    review = _sulphur_paths_review(root, review)
    review = _motion_qnorm_review(root, review)
    successor = community.read(root)
    for relative, expected in review['files'].items():
        expected = community.current_source(successor, relative, expected)
        target = root / relative
        if (Path(relative).is_absolute() or '..' in Path(relative).parts or target.is_symlink()
                or not target.resolve().is_relative_to(root) or not target.is_file()
                or not re.fullmatch(r'[0-9a-f]{64}', expected)
                or hashlib.sha256(target.read_bytes()).hexdigest() != expected):
            raise ValueError('Reviewed H27 source/workflow changed: ' + relative)
    if (len(set(review['accepted_media_sha256'])) != 8
            or len(set(review['human_feedback_sha256'])) != 2
            or any(not re.fullmatch(r'[0-9a-f]{64}', value)
                   for value in [*review['accepted_media_sha256'], *review['human_feedback_sha256']])):
        raise ValueError('H27 human/media binding incomplete')
    index_name = 'examples/workflows/93-director-reviewed/index.json'
    if index_name not in review['workflow_files']:
        raise ValueError('H27 workflow index missing')
    index = json.loads((root / index_name).read_text(encoding='utf8'))
    rows = index['workflows']
    if ({row['case_id'] for row in rows} != {'single', 'two_pass', 'hyperflow-v2', 'record',
                                          'author3', 'custom8', 'hyperflow8_refine3'}
            or len(rows) != 7
            or {value for row in rows for value in row['source_media_sha256']} != set(review['accepted_media_sha256'])
            or {row['human_feedback_sha256'] for row in rows} != set(review['human_feedback_sha256'])
            or any(row['path'] not in review['workflow_files']
                   or row['workflow_sha256'] != review['files'].get(row['path']) for row in rows)):
        raise ValueError('H27 workflows refer to different human media or saved graph')
    return review


def reviewed_h27_sites(root, sites):
    review = _h27_review(root)
    if review is None:
        return sites
    old_keys = {_key(row) for row in review['previous_sites']}
    if not old_keys <= {_key(row) for row in sites}:
        raise ValueError('H27 source review cannot relabel a different baseline')
    historical = [row for row in sites if _key(row) not in old_keys] + review['reviewed_sites']
    return community.effective_sites(community.read(root), historical)


def _reaches(edges, source, target):
    pending, seen = [source], set()
    while pending:
        current = pending.pop()
        if current == target:
            return True
        if current not in seen:
            seen.add(current)
            pending.extend(edges[current] - seen)
    return False


def _effect_nodes(entry):
    """Require independent EAV/Relay controls on both stages and cold HIGH."""
    configured = entry.get("external_effect_nodes")
    if not isinstance(configured, dict) or set(configured) != {"workflow", "resume_workflow"}:
        return None
    full, resume = configured["workflow"], configured["resume_workflow"]
    names = {"eav", "prompt_relay"}
    if (not isinstance(full, dict) or set(full) != names
            or not isinstance(resume, dict) or set(resume) != names):
        return None
    if not all(isinstance(full[name], list) and len(full[name]) == 2 for name in names):
        return None
    full_ids = [node_id for name in ("eav", "prompt_relay") for node_id in full[name]]
    resume_ids = [resume[name] for name in ("eav", "prompt_relay")]
    if (len(full_ids) != 4 or any(type(node_id) is not int for node_id in full_ids)
            or len(set(full_ids)) != 4 or any(type(node_id) is not int for node_id in resume_ids)
            or len(set(resume_ids)) != 2):
        return None
    return configured


def _admission_issues(site, entry, root, routes, live_ids):
    issues = []
    route = routes.get(entry.get("route"))
    if route is None:
        return [{"kind": "unknown_route", "site": site}]
    stages = entry.get("stage_nodes")
    if (not isinstance(stages, list) or len(stages) != 2
            or any(not isinstance(stage, str) or not stage for stage in stages)
            or not set(stages) <= set(route.public_nodes)):
        issues.append({"kind": "missing_public_stages", "site": site})
        return issues
    if live_ids is None:
        issues.append({"kind": "live_stage_registration_not_checked", "site": site})
    elif not set(stages) <= set(live_ids):
        issues.append({"kind": "stage_not_registered", "site": site})
    if not isinstance(entry.get("variant"), str) or not entry["variant"].strip():
        issues.append({"kind": "missing_variant", "site": site})
    if entry.get("external_effects") != {"eav": "supported", "prompt_relay": "supported"}:
        issues.append({"kind": "external_effects_not_qualified", "site": site})
    effect_nodes = _effect_nodes(entry)
    if effect_nodes is None:
        issues.append({"kind": "missing_independent_effect_nodes", "site": site})
    for key in ("workflow", "resume_workflow"):
        try:
            by_id, edges = _workflow_graph(root, entry[key])
        except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError):
            issues.append({"kind": "missing_or_invalid_" + key, "site": site})
            continue
        if key == "workflow":
            ids = entry.get("workflow_stage_ids")
            valid = (isinstance(ids, list) and len(ids) == 2
                     and all(type(value) is int for value in ids) and ids[0] != ids[1]
                     and all(by_id.get(node_id) == kind for node_id, kind in zip(ids, stages))
                     and _reaches(edges, ids[0], ids[1]))
        else:
            high_id, source_id = entry.get("resume_stage_id"), entry.get("resume_source_id")
            source_type = entry.get("resume_source_type")
            valid = (type(high_id) is int and type(source_id) is int and high_id != source_id
                     and isinstance(source_type, str) and source_type.strip()
                     and by_id.get(high_id) == stages[1] and by_id.get(source_id) == source_type
                     and live_ids is not None and source_type in live_ids
                     and _reaches(edges, source_id, high_id)
                     and (stages[0] == stages[1] or stages[0] not in by_id.values())
                     and (stages[0] != stages[1]
                          or sum(kind == stages[0] for kind in by_id.values()) == 1))
        if not valid:
            issues.append({"kind": "invalid_stage_topology_" + key, "site": site})
        if effect_nodes is not None:
            configured = effect_nodes[key]
            if key == "workflow":
                targets = (ids if isinstance(ids, list) and len(ids) == 2
                           and all(type(node_id) is int for node_id in ids)
                           else (None, None))
                pairs = ((name, configured[name][index], target)
                         for name in ("eav", "prompt_relay")
                         for index, target in enumerate(targets))
                excluded = {node_id for node_id in targets if node_id is not None}
            else:
                pairs = ((name, configured[name], high_id)
                         for name in ("eav", "prompt_relay"))
                excluded = {high_id, source_id}
            for name, effect_id, target in pairs:
                node_type = by_id.get(effect_id)
                if (effect_id in excluded or node_type not in route.public_nodes
                        or live_ids is None or node_type not in live_ids
                        or not _reaches(edges, effect_id, target)):
                    issues.append({"kind": "invalid_" + name + "_topology_" + key,
                                   "site": site, "effect_node_id": effect_id,
                                   "stage_node_id": target})
    return issues


def reviewed_dec09_reference_scope_sites(root, sites, successor):
    """D02 changes default route selection, not the set or wiring of samplers.

    Reversing the one assignment and two route-variable references gives the
    previous whole-module AST. Pin both full builder identities; neither the
    community manifest's recalculated file SHA nor this receipt admits any
    other builder or any further change to the sampled route.
    """
    scope = Path(root) / "h3_t8/director_reference_scope.py"
    if successor is None or not scope.is_file():
        return sites
    if scope.is_symlink() or hashlib.sha256(scope.read_bytes()).hexdigest() != "89c869e4f944c0cf9405d37367a37c6f085b3b9cc81a0a30c523a704358b9f0f":
        raise ValueError("D02 reviewed reference scope source changed")
    base = ("h3_t8/director_generation.py", "build_director_generation_prompt",
            "<director_graph_builder>", "c42e6bae72a9c557c19c7dc70a6dcb8f42569adfab948b4baf4e70a766c8099a")
    reviewed = "94e44fdaecc1c34b320adb66c63262206607210658960da4d856c15f40e52ceb"
    if sum(_key(row) == base for row in sites) != 1:
        raise ValueError("D02 must inherit the exact previous Director builder")
    return [{**row, "call_sha256": reviewed} if _key(row) == base else row for row in sites]


def audit(root, baseline, admissions, routes, live_ids=None):
    if baseline.get("schema") != SCHEMA or set(baseline) != {"schema", "scope", "sites"}:
        raise ValueError("Invalid new-sampling baseline schema")
    if admissions.get("schema") != SCHEMA or set(admissions) != {"schema", "entries"}:
        raise ValueError("Invalid new-sampling admissions schema")
    successor = community.read(root)
    if successor is not None:
        community.verify_inputs(root, successor, _workflow_graph, _reaches)
    current = discover(root)
    baseline_sites, layout_omissions = reviewed_layout_sites(root, baseline)
    baseline_sites = reviewed_model_choice_sites(root, baseline_sites)
    baseline_sites = reviewed_h21_sites(root, baseline_sites)
    baseline_sites = reviewed_h24_sites(root, baseline_sites)
    baseline_sites = reviewed_h27_sites(root, baseline_sites)
    baseline_sites = reviewed_dec09_reference_scope_sites(root, baseline_sites, successor)
    old = Counter(_key(site) for site in baseline_sites)
    now = Counter(_key(site) for site in current)
    new = now - old
    removed = old - now
    issues = [{"kind": "existing_sampling_site_changed_or_removed", "site": list(key), "count": count}
              for key, count in removed.items()]
    listed = {}
    for entry in admissions["entries"]:
        key = tuple(entry.get("site", ()))
        if len(key) != 4 or key in listed:
            raise ValueError("Duplicate or malformed admission site")
        listed[key] = entry
    for key, count in new.items():
        site = {"path": key[0], "symbol": key[1], "callee": key[2], "call_sha256": key[3]}
        entry = listed.get(key)
        if entry is None or count != 1:
            issues.append({"kind": "new_sampling_site_requires_admission", "site": site, "count": count})
        else:
            issues.extend(_admission_issues(site, entry, root, routes, live_ids))
    for key in listed:
        if key not in new:
            issues.append({"kind": "stale_or_unneeded_admission", "site": list(key)})
    return {"schema": SCHEMA, "status": "pass" if not issues else "fail",
            "declared_baseline_sites": len(baseline["sites"]),
            "reviewed_absent_root_alias_sites": len(layout_omissions),
            "baseline_sites": sum(old.values()), "current_sites": sum(now.values()),
            "new_sites": sum(new.values()), "removed_sites": sum(removed.values()),
            "issues": issues,
            "qualification": "AST and frontend-topology tripwire only; historical routes, delegated calls "
                             "not matching this scanner, Director dynamic branches not exercised by AST, runtime effect calls, Core import/execution "
                             "and future source completeness still require review."}


def guard(root, baseline):
    """Dependency-free CI check; local admission precedes baseline refresh."""
    if community.read(root) is not None:
        frozen = Path(root) / BASELINE.relative_to(ROOT)
        if baseline != json.loads(frozen.read_text(encoding="utf-8")):
            raise ValueError("Community guard requires the immutable sampling baseline")
    return audit(root, baseline, {"schema": SCHEMA, "entries": []}, {})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capture", "compare", "guard"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--admissions", type=Path)
    parser.add_argument("--live-core", action="store_true",
                        help="Required to qualify any new admitted public stage IDs")
    options = parser.parse_args()
    if options.mode != "guard" and options.output is None:
        parser.error("capture and compare require --output")
    if options.mode == "guard" and (options.admissions is not None or options.live_core):
        parser.error("guard is source-only; use compare for local admission qualification")
    target = options.output.resolve() if options.output is not None else None
    if target is not None:
        if target.exists() or not target.is_relative_to(ROOT / "artifacts"):
            parser.error("Use a new private artifacts output")
        target.parent.mkdir(parents=True, exist_ok=True)
    if options.mode == "capture":
        report = {"schema": SCHEMA, "scope": "production Python sampler calls and Director dynamic graph builders",
                  "sites": discover(ROOT)}
    elif options.mode == "guard":
        baseline = json.loads(options.baseline.read_text(encoding="utf8"))
        report = guard(ROOT, baseline)
    else:
        sys.path.insert(0, str(ROOT))
        from h3_t8.modular_sampling.catalogue import ROUTES
        baseline = json.loads(options.baseline.read_text(encoding="utf8"))
        admissions = ({"schema": SCHEMA, "entries": []} if options.admissions is None else
                      json.loads(options.admissions.read_text(encoding="utf8")))
        live_ids = None
        if options.live_core:
            from tools.audit_modular_sampling_compat import capture
            live_ids = {node["id"] for node in capture()["nodes"]}
        report = audit(ROOT, baseline, admissions, {route.id: route for route in ROUTES}, live_ids)
    if target is not None:
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps({key: value for key, value in report.items() if key not in {"sites", "issues"}}, ensure_ascii=False))
    return 0 if report.get("status", "pass") == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
