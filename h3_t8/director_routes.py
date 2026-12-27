"""Same-origin director services.

D1 owns the persistent project/asset contract. D2a–D2c add explicit,
validated native-generation routes that use Core's normal in-process queue.
D3 either compiles the four compatible H3 route patches or hands the user an
exact allow-listed native workflow; it never disguises a handoff as a queue.
"""

from __future__ import annotations

import asyncio
import json
from functools import wraps
from pathlib import Path
import time
import uuid
from copy import deepcopy

from .director_project import (
    ProjectConflict,
    ProjectStore,
    compile_project,
    contained,
    identity,
    inspect_reconnection,
    exact_generation_seed,
    generation_project_intent,
    new_project,
    validate_project,
    referenced_assets,
    atomic_json,
    sha,
)
from .director_generation import (
    build_director_generation_prompt,
    cancel_director_prompt,
    director_model_catalog,
    director_job_status,
    queue_director_prompt,
)
from .director_workflow_export import export_director_split_workflow
from .director_outcomes import (
    AmbiguousPrompt, prime_request_index, receipt_owner, require_unique_prompt, scan_request_receipts, terminal_payload,
)
from .director_capabilities import inspect_director_capabilities
from .director_d3 import export_d3_package, handoff_d3_route, inspect_d3_routes
from .director_batch import (
    attempt_generation, batch_cursor, batch_status, capture_resources, create_batch, cursor_is_current, load_batch,
    retry_batch_item, validate_attempt_outputs, verify_resources,
    batch_selection, selected_project, compile_batch_selection,
)

PREFIX = "/minimax_h3_t8/director"
_REGISTERED = False
_GENERATE_LOCK = asyncio.Lock()
_CORE_EPOCH = str(uuid.uuid4())
_FILM_EXPORT_LOCK = asyncio.Lock()
_FILM_EXPORT_TASKS = {}
_FILM_ASR_TASKS = {}
_FILM_ASR_LOCK = asyncio.Lock()
_DIRECTOR_UI_MODULES = frozenset((
    "assets_ui.mjs", "bundle_ui.mjs", "candidate_diagnostics.mjs", "caption_ui.mjs", "caption_words_ui.mjs", "compare_ui.mjs",
    "content_hash.mjs", "continuity_recipes.mjs", "creation_library.mjs", "creation_ui.mjs",
    "control_state.mjs", "control_ui.mjs", "control_ui.css",
    "dialogue_ui.mjs", "film_ui.mjs", "film_lut_ui.mjs", "mask_author_ui.mjs", "frame_ui.mjs", "layout_ui.mjs", "modal_ui.mjs", "preflight_ui.mjs",
    "keyframes_state.mjs", "keyframes_ui.mjs", "keyframes_ui.css",
    "prompt_batch.mjs", "prompt_batch_ui.mjs",
    "mix_ui.mjs", "radar_state.mjs", "radar_ui.mjs", "references_ui.mjs", "reference_board_ui.mjs", "rhythm_ui.mjs", "sampling_ui.mjs", "scene_continuity_ui.mjs", "session.mjs",
    "storyboard_ui.mjs", "tasks_ui.mjs", "transition_ui.mjs", "trim_ui.mjs", "workbench.mjs", "workbench.css",
))


def _director_prompt_receipt(store, prompt_id):
    """Find one original owner; completed or ambiguous matches still count."""
    records, prompts = scan_request_receipts(store, prompt_id=prompt_id)
    if not prompts.get(prompt_id):
        return None
    require_unique_prompt(prompts, prompt_id)
    path, receipt = next((path, receipt) for path, receipt in records.items()
                         if isinstance(receipt, dict) and receipt.get("prompt_id") == prompt_id)
    if receipt.get("state") != "queued":
        return None
    receipt_owner(receipt)
    return path, receipt


def _observe_director_job(store, prompt_id):
    """Observe and persist under the caller's generation lock, not UI ownership.

    No tracker, generation or project edit is performed. Missing/ambiguous
    receipts do not acquire an inferred owner. Atomic write failures propagate.
    """
    try:
        match = _director_prompt_receipt(store, prompt_id)
    except ValueError as error:
        return {"prompt_id": prompt_id, "state": "needs_review", "outputs": {}, "integrity_error": str(error)}
    if match is not None:
        path, receipt = match
        terminal = receipt.get("terminal")
        if terminal is not None:
            payload = terminal_payload(terminal)
            if payload is None or ("prompt_id" in terminal and terminal["prompt_id"] != prompt_id):
                return {"prompt_id": prompt_id, "state": "needs_review", "outputs": {},
                        "integrity_error": "已保存终态损坏；没有用当前 Core 状态覆盖原回执。"}
            try:
                if payload["state"] == "success":
                    import folder_paths
                    validate_attempt_outputs(receipt, *receipt_owner(receipt), path.stem,
                                             payload["outputs"], folder_paths.get_output_directory())
            except ValueError as error:
                return {"prompt_id": prompt_id, "state": "needs_review", "outputs": {}, "integrity_error": str(error)}
            return {"prompt_id": prompt_id, **payload, "progress": None,
                    "recovered_by": "request_receipt"}
    observed = director_job_status(prompt_id)
    if isinstance(observed, dict) and "prompt_id" in observed and observed["prompt_id"] != prompt_id:
        return {"prompt_id": prompt_id, "state": "needs_review", "outputs": {},
                "integrity_error": "Core 返回另一任务的身份；没有将该状态或输出用于原回执。"}
    state = observed.get("state") if isinstance(observed, dict) else None
    if isinstance(state, str) and state in {"success", "error", "cancelled"}:
        payload = terminal_payload(observed)
        if payload is None:
            return {"prompt_id": prompt_id, "state": "needs_review", "outputs": {},
                    "integrity_error": "Core 终态输出形状损坏；没有写入完成回执。"}
        if match is not None:
            try:
                if state == "success":
                    import folder_paths
                    validate_attempt_outputs(receipt, *receipt_owner(receipt), path.stem,
                                             payload["outputs"], folder_paths.get_output_directory())
            except ValueError as error:
                return {"prompt_id": prompt_id, "state": "needs_review", "outputs": {}, "integrity_error": str(error)}
            receipt["terminal"] = payload
            atomic_json(path, receipt)
    return observed


def _record_deleted_queue_receipt(store, prompt_id):
    """Persist only a confirmed queue deletion, never a running interruption."""
    try:
        match = _director_prompt_receipt(store, prompt_id)
    except AmbiguousPrompt:
        return False
    if match is None:
        return False
    path, receipt = match
    if receipt.get("terminal") is not None:
        return False
    receipt["terminal"] = {"state": "cancelled", "outputs": {}}
    receipt["cancelled_at"] = time.time()
    atomic_json(path, receipt)
    return True


def _resolve_director_resource(folder, name):
    if folder == "fun_control_selection":
        from .h3_fun_control_advanced import _resolve_fun_control_path

        return _resolve_fun_control_path(name)[0]
    if folder == "hyperflow_selection":
        from .nodes_hyperflow_advanced import _resolve

        return _resolve(name)
    if folder == "semantic_bridge":
        from .nodes_semantic_bridge import resolve_model

        return resolve_model(name)
    import folder_paths

    path = folder_paths.get_full_path(folder, name)
    if not path:
        raise ValueError(f"冻结批次缺少所选模型：{folder}/{name}")
    return path


def _low_take_parent(store, owner, shot_id, request_id):
    from .director_stage_reuse import is_low_preview, preview_stage, reuse_reports

    request_id = identity(request_id)
    path = contained(store.root, f"requests/{request_id}.json")
    receipts, prompts = scan_request_receipts(store, request_ids=(request_id,))
    receipt = receipts.get(path)
    if not isinstance(receipt, dict) or receipt_owner(receipt) != (owner, shot_id):
        raise ValueError("所选试镜不属于当前项目和镜头")
    if receipt.get("state") != "queued":
        raise ValueError("所选试镜还没有可确认的完成回执")
    prompt_id = identity(receipt["prompt_id"])
    require_unique_prompt(prompts, prompt_id)
    snap = receipt.get("snapshot") or {}
    if not is_low_preview(snap.get("recipe")):
        raise ValueError("请选择已完成的一采试镜，不用成片 MP4 作为潜空间")
    terminal = receipt.get("terminal")
    if terminal is None:
        terminal = director_job_status(prompt_id)
    outputs = terminal.get("outputs") if isinstance(terminal, dict) and terminal.get("state") == "success" else None
    if outputs is not None and not any(row["node_id"] == "9" for row in reuse_reports(outputs)):
        raise ValueError("该试镜未返回 LOW 阶段报告；不能据此判断文件缺失，也不会自动重采。")
    parent = preview_stage(outputs)
    if parent is None:
        raise ValueError("该试镜没有已验证的 LOW 潜空间；不会改用别的版本或自动重采。")
    return dict(parent, request_id=request_id, prompt_id=prompt_id, source_shot_rev=receipt.get("shot_rev"),
                snapshot_sha256=receipt["snapshot_sha256"], seed=snap["seed"])


def _request_values(project, shot_id, seed, take_operation):
    result = {"project": project, "shot_id": shot_id, "seed": seed}
    if take_operation is not None:
        result["take_operation"] = take_operation
    return result


def _semantic_request_fingerprint(values):
    return sha({**values, "project": generation_project_intent(values["project"])})


def _same_request_receipt(receipt, values, exact, semantic):
    if receipt.get("fingerprint") == exact:
        return True
    if receipt.get("project_id") != values["project"].get("id") or receipt.get("shot_id") != values["shot_id"]:
        return False
    recorded = receipt.get("semantic_fingerprint")
    if recorded is not None:
        return recorded == semantic
    # Backward compatible: only infer a pre-upgrade intent from a sealed
    # snapshot that reproduces its original exact fingerprint. Promotion
    # may have replaced the supplied seed; ambiguity keeps exact-only reuse.
    snap = receipt.get("snapshot")
    if not isinstance(snap, dict) or sha(snap) != receipt.get("snapshot_sha256"):
        return False
    project = snap.get("project")
    if not isinstance(project, dict) or project.get("id") != receipt["project_id"] or snap.get("shot_id") != values["shot_id"]:
        return False
    old = _request_values(project, snap["shot_id"], snap.get("seed"), snap.get("take_operation"))
    return sha(old) == receipt.get("fingerprint") and _semantic_request_fingerprint(old) == semantic


def _preflight_low_artifact(parent):
    from .modular_sampling import storage
    from .modular_sampling.nodes import _stage_store_root

    try:
        storage.probe_completed_stage(_stage_store_root(), parent["artifact_path"], parent["artifact_sha256"], "native_low")
    except FileNotFoundError as error:
        raise ValueError("已收到 LOW 阶段报告，但阶段文件已缺失；不会提交升高清或自动重采。") from error
    except (OSError, ValueError) as error:
        raise ValueError(f"已收到 LOW 阶段报告，但阶段文件校验未通过；未提交升高清：{error}") from error


async def _submit_director_request_locked(store, project, shot_id, seed, request_id, client_id=None, *,
                                          built=None, take_operation=None):
    """Exactly-once receipt and Core queue submission under _GENERATE_LOCK."""
    request_id = identity(request_id)
    shot_id = identity(shot_id)
    try:
        seed = exact_generation_seed(seed)
    except (ValueError, TypeError) as error:
        return {"error": str(error), "submission_state": "not_submitted"}, 400
    request_inputs = _request_values(project, shot_id, seed, take_operation)
    fingerprint = sha(request_inputs)
    semantic = _semantic_request_fingerprint(request_inputs)
    receipt_path = contained(store.root, f"requests/{request_id}.json")
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if not _same_request_receipt(receipt, request_inputs, fingerprint, semantic):
            raise ValueError("同一个请求 ID 对应不同配置；请新建生成请求")
        if receipt.get("state") == "queued":
            # An idempotent retry must not return a different prompt merely
            # because the original request fingerprint still matches.
            if receipt.get("snapshot") is not None or receipt.get("snapshot_sha256") is not None:
                if receipt_owner(receipt) != (project["id"], shot_id):
                    raise ValueError("请求与生成回执归属不一致")
            return receipt["result"], 200
        return {"error": "提交状态尚未确认；请先按任务 ID 查询，不会自动重发", "prompt_id": receipt.get("prompt_id")}, 409
    if built is None:
        try:
            parent = None
            operation = None
            if take_operation is not None:
                from .director_stage_reuse import apply_take_operation

                if not isinstance(take_operation, dict):
                    raise ValueError("试镜请求格式无效")
                operation = take_operation.get("kind")
                if operation == "promote_preview":
                    parent = await asyncio.to_thread(_low_take_parent, store, identity(project["id"]), shot_id,
                                                     take_operation.get("request_id"))
                    await asyncio.to_thread(_preflight_low_artifact, parent)
                    seed = exact_generation_seed(parent["seed"])
                elif operation != "low_preview":
                    raise ValueError("未知试镜操作")
            built = await asyncio.to_thread(
                build_director_generation_prompt, project, shot_id, store, seed=seed,
            )
            if operation is not None:
                apply_take_operation(built, operation, parent)
        except (ValueError, KeyError, TypeError, FileNotFoundError) as error:
            # No receipt/reservation or queue operation exists at this point.
            # The client may release its pending ID only with this explicit proof;
            # ambiguous errors AFTER reservation must retain the original ID.
            return {"error": str(error), "submission_state": "not_submitted"}, 400
    prompt_id = str(uuid.uuid4())
    # Save the input AND compiled graph before queueing. Neither a later edit nor
    # an ambiguous queue response may replace this generation's configuration.
    snapshot = {
        "schema": "t8.director.generation_snapshot", "version": 1,
        "project": project, "shot_id": shot_id, "seed": seed,
        "prompt": built["prompt"], "report": built.get("report"),
        "recipe": built.get("recipe"), "sampling": built.get("sampling"),
        "d3_routes": built.get("d3_routes", []),
    }
    if take_operation is not None:
        snapshot["take_operation"] = take_operation
    snapshot = deepcopy(snapshot)
    snapshot_fields = {"snapshot": snapshot, "snapshot_sha256": sha(snapshot)}
    atomic_json(receipt_path, {"state": "submitting", "fingerprint": fingerprint, "semantic_fingerprint": semantic,
                               "prompt_id": prompt_id, "core_epoch": _CORE_EPOCH,
                               "project_id": project["id"], "shot_id": shot_id,
                               **snapshot_fields})
    try:
        prompt_id = await queue_director_prompt(built["prompt"], client_id, prompt_id=prompt_id)
    except Exception:
        # Unknown history cannot prove a queue write did not happen; retaining
        # the reservation prevents an automatic duplicate on a lost response.
        raise
    result = {
        "prompt_id": prompt_id, "recipe": built["recipe"],
        "d3_routes": built.get("d3_routes", []), "seed": built["seed"],
        "turbo_lora": built["turbo_lora"], "sampling": built["sampling"],
        "report": built["report"],
    }
    shot_source = next((shot for shot in project.get("doc", {}).get("shots", []) if shot.get("id") == shot_id), {})
    atomic_json(receipt_path, {
        "state": "queued", "fingerprint": fingerprint, "semantic_fingerprint": semantic, "prompt_id": prompt_id,
        "core_epoch": _CORE_EPOCH,
        "project_id": project["id"], "shot_id": shot_id,
        "shot_rev": shot_source.get("rev"), "submitted_at": time.time(), "result": result,
        **snapshot_fields,
    })
    return result, 202


def director_result_snapshot(store, project_id, request_id):
    """Read one immutable source snapshot without inferring missing legacy data."""
    project_id, request_id = identity(project_id), identity(request_id)
    path = contained(store.root, f"requests/{request_id}.json")
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(receipt, dict) or receipt.get("project_id") != project_id:
        raise ValueError("此版本不属于当前项目")
    snapshot = receipt.get("snapshot")
    if not isinstance(snapshot, dict):
        return {"complete": False, "reason": "旧版本未保存完整配置快照，不能精确还原"}
    receipt_owner(receipt)  # Checks the snapshot digest as well as its ownership.
    return {"complete": True, "sha256": receipt["snapshot_sha256"], "snapshot": snapshot,
            "project_id": project_id, "request_id": request_id, "prompt_id": receipt.get("prompt_id")}


def copy_version_project(store, project_id, request_id, new_project_id):
    """Explicitly save a new project; never overwrite the source or current draft."""
    new_project_id = identity(new_project_id)
    if new_project_id == identity(project_id):
        raise ValueError('版本草稿必须使用新项目身份，不能覆盖原工程')
    source = director_result_snapshot(store, project_id, request_id)
    if not source['complete']:
        raise ValueError(source['reason'])
    snapshot = source['snapshot']
    project = validate_project(snapshot['project'])
    selected = next((shot for shot in project['doc']['shots'] if shot['id'] == snapshot['shot_id']), None)
    if selected is None:
        raise ValueError('快照缺少生成镜头')
    seed = snapshot.get('seed')
    if type(seed) is not int or not 0 <= seed <= 2**53-1:
        raise ValueError('快照种子超出页面可精确保存范围；请保留原始快照，不舍入还原')
    reference = {'project_id': project_id, 'request_id': request_id, 'snapshot_sha256': source['sha256']}
    try:
        existing = store.load(new_project_id)
    except FileNotFoundError:
        existing = None
    if existing:
        if existing.get('versionSource') != reference:
            raise ValueError('此项目身份已用于不同内容，拒绝覆盖')
        return {'id': new_project_id, 'revision': existing['revision'], 'already_created': True}
    assets = {asset['id']: asset for asset in project['assets']}
    for asset_id in referenced_assets(project):
        original = assets.get(asset_id)
        actual = store.asset(asset_id, verify=True)
        if not original or any(original.get(key) != actual.get(key) for key in ('sha256', 'size', 'kind')):
            raise ValueError('快照素材身份已改变，不能静默替换后复制版本')
    project.update(id=new_project_id, revision=0, title=project['title'][:180]+' · 版本草稿',
                   current=selected['id'], versionSource=reference)
    selected['seed'] = seed
    for shot in project['doc']['shots']:
        shot.pop('adoptedResultId', None)
        shot.pop('filmTrim', None)
    saved = store.save(project, 0)
    return {'id': new_project_id, 'revision': saved['revision'], 'already_created': False}


def director_project_results(store, project_id, status_lookup=director_job_status, *, shot_ids=(), output_root=None):
    """Recover a project's queued and finished shots from durable request receipts.

    Core history may disappear after a restart, so terminal output metadata is
    copied into the receipt the first time it is observed.  The media remains
    in Core's output directory and is served by Core's normal /view route.
    """
    project_id = identity(project_id)
    receipts, prompts = scan_request_receipts(store, project_id=project_id)
    from .director_bundle import imported_results
    records = imported_results(store, project_id, output_root)
    from .director_external import external_results
    records.extend(external_results(store, project_id, output_root))
    for path, receipt in receipts.items():
        pending_write = None
        try:
            if not isinstance(receipt, dict):
                continue
            result = receipt.get("result") or {}
            if not isinstance(result, dict):
                continue
            report = result.get("report") or {}
            if not isinstance(report, dict):
                continue
            owner = receipt.get("project_id") or report.get("project_id")
            if owner != project_id or receipt.get("state") != "queued":
                continue
            selection = report.get("selection") or {}
            shot_id = receipt.get("shot_id") or (selection.get("shot_id") if isinstance(selection, dict) else None)
            if not shot_id:
                continue
            prompt_id = identity(receipt["prompt_id"])
            owner_error = None
            try:
                require_unique_prompt(prompts, prompt_id)
                receipt_owner(receipt)
            except ValueError as error:
                owner_error = str(error)
            snapshot_available = not owner_error and isinstance(receipt.get("snapshot"), dict)
            terminal = receipt.get("terminal")
            observed = None if owner_error else (terminal if terminal is not None else status_lookup(prompt_id))
            state, outputs = "needs_review" if owner_error else "unknown", {}
            terminal_states = {"success", "error", "cancelled"}
            if isinstance(observed, dict) and "prompt_id" in observed and observed["prompt_id"] != prompt_id:
                state = "needs_review"
                owner_error = "Core 返回另一任务的身份；没有将该状态或输出用于原回执。"
            elif isinstance(observed, dict):
                observed_state = observed.get("state")
                if isinstance(observed_state, str) and observed_state in terminal_states:
                    raw_outputs = observed.get("outputs", {})
                    if isinstance(raw_outputs, dict):
                        try:
                            if observed_state == "success" and output_root is not None:
                                validate_attempt_outputs(receipt, project_id, shot_id, path.stem, raw_outputs, output_root)
                            state, outputs = observed_state, raw_outputs
                        except ValueError as error:
                            state, owner_error = "needs_review", str(error)
                    else:
                        state = "needs_review"
                elif terminal is None and isinstance(observed_state, str) and observed_state in {"queued", "running"}:
                    state = observed_state
                elif terminal is not None:
                    state = "needs_review"
            elif terminal is not None:
                state = "needs_review"
            if terminal is None and state in terminal_states:
                terminal = terminal_payload(observed)
                receipt["terminal"] = terminal
                pending_write = receipt
            # Only comparable, finite timestamps are safe to sort and send
            # to the browser. Preserve the legacy file-time fallback.
            timestamp = receipt.get("submitted_at")
            if type(timestamp) not in (int, float) or not 0 < timestamp < 2**53:
                timestamp = None
            records.append({
                "shot_id": shot_id,
                "prompt_id": prompt_id,
                "state": state,
                "outputs": outputs,
                "recipe": result.get("recipe", "director"),
                "submitted_at": timestamp or path.stat().st_mtime,
                "shot_rev": receipt.get("shot_rev"),
                "request_id": path.stem,
                "seed": result.get("seed"),
                "snapshot_available": snapshot_available,
            })
            from .director_stage_reuse import is_low_preview, preview_stage
            if is_low_preview(records[-1]["recipe"]):
                records[-1]["preview_only"] = True
                records[-1]["low_stage"] = preview_stage(outputs) if state == "success" else None
            if isinstance(report.get("low_parent"), dict):
                records[-1]["low_parent"] = report["low_parent"]
            if not owner_error and isinstance(receipt.get("snapshot"), dict):
                frozen_report = receipt["snapshot"].get("report")
                frozen_shots = frozen_report.get("shots") if isinstance(frozen_report, dict) else None
                if isinstance(frozen_shots, list):
                    frozen_shot = next((row for row in frozen_shots
                                        if isinstance(row, dict) and row.get("id") == shot_id), {})
                    submission = frozen_shot.get("reference_submission")
                    submitted = submission.get("content_sha256") if isinstance(submission, dict) else None
                    if isinstance(submitted, str) and len(submitted) == 64:
                        records[-1]["reference_submission_sha256"] = submitted
            if state == "needs_review":
                records[-1]["integrity_error"] = owner_error or "生成回执的终态结构需核对；没有自动重发或把它当作可播放的成功片。"
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            # A damaged unrelated receipt must not hide the remaining films.
            continue
        if pending_write is not None:
            # Reading an unrelated bad receipt may be skipped; failure to save
            # an actually observed terminal must not masquerade as success.
            atomic_json(path, pending_write)
            if timestamp is None:
                # Preserve the legacy mtime sorting behavior after the atomic
                # write, as before; do not invent a request timestamp.
                records[-1]["submitted_at"] = path.stat().st_mtime
    if output_root is not None:
        # Older Director tasks predate request receipts. Their SafeAVSave prefix
        # is deterministic: T8_Director/<project UUID first 8>/<shot UUID first 8>.
        # Only recover files for shot identities supplied by this project page.
        root = Path(output_root).resolve()
        folder = root / "T8_Director" / project_id[:8]
        if not folder.resolve().is_relative_to(root):
            raise ValueError("成片目录越界")
        known_media = {
            ((item.get("subfolder") or "").replace("\\", "/").strip("/"), item["filename"])
            for record in records
            for output in record["outputs"].values()
            if isinstance(output, dict)
            for item in (output["images"] if isinstance(output.get("images"), (list, tuple)) else ())
            if isinstance(item, dict) and isinstance(item.get("filename"), str)
            and (item.get("subfolder") is None or isinstance(item.get("subfolder"), str))
        }
        # Pre-receipt files only encode eight characters. A collision does
        # not prove ownership by either shot; never duplicate or guess a take.
        owners = {}
        for raw_shot_id in shot_ids:
            shot_id = identity(raw_shot_id)
            owners.setdefault(shot_id[:8], set()).add(shot_id)
        subfolder = f"T8_Director/{project_id[:8]}"
        for prefix, matches in owners.items():
            if len(matches) != 1:
                continue
            shot_id, = matches
            for media in folder.glob(f"{prefix}_*.mp4"):
                if (subfolder, media.name) in known_media or not media.is_file() or media.is_symlink():
                    continue
                try:
                    info = media.stat()
                except FileNotFoundError:
                    continue
                if not info.st_size:
                    continue
                records.append({
                    "shot_id": shot_id, "prompt_id": None, "state": "success",
                    "outputs": {"legacy": {"images": [{
                        "filename": media.name,
                        "subfolder": subfolder,
                        "type": "output",
                    }]}},
                    "recipe": "既有成片", "submitted_at": info.st_mtime,
                    "shot_rev": None, "recovered_by": "project_and_shot_output_prefix",
                })
    records.sort(key=lambda item: (item["submitted_at"], item["prompt_id"] or ""), reverse=True)
    return {"project_id": project_id, "results": records}


def get_store():
    import folder_paths

    return ProjectStore(
        folder_paths.get_user_directory(), folder_paths.get_input_directory()
    )


def register_director_routes():
    global _REGISTERED
    if _REGISTERED:
        return True
    try:
        from aiohttp import web
        from server import PromptServer
    except ImportError:
        # CPU/schema tools do not necessarily have the Core server module initialized.
        return False
    server = getattr(PromptServer, "instance", None)
    if server is None:
        return False
    routes = server.routes

    def guarded(function):
        @wraps(function)
        async def call(request):
            try:
                return await function(request)
            except ProjectConflict as error:
                return web.json_response(
                    {"error": str(error), "code": "revision_conflict"}, status=409
                )
            except FileNotFoundError:
                return web.json_response(
                    {"error": "项目或素材不存在，请重连；当前草稿不会被覆盖"},
                    status=404,
                )
            except (ValueError, KeyError, TypeError) as error:
                return web.json_response({"error": str(error)}, status=400)
            except Exception as error:
                import logging

                logging.exception("Director service failed")
                return web.json_response(
                    {
                        "error": f"保存／读取失败，可保留草稿后重试：{type(error).__name__}"
                    },
                    status=500,
                )

        return call

    @routes.get(PREFIX + "/projects")
    @guarded
    async def projects(_request):
        return web.json_response(
            {"projects": await asyncio.to_thread(get_store().list)}
        )

    @routes.get(PREFIX + "/projects/{project_id}")
    @guarded
    async def load(request):
        project = await asyncio.to_thread(
            get_store().load, request.match_info["project_id"]
        )
        return web.json_response(project)

    @routes.post(PREFIX + "/projects/{project_id}")
    @guarded
    async def save(request):
        body = await request.json()
        if identity(request.match_info["project_id"]) != body["project"]["id"]:
            raise ValueError("项目路径与内容身份不一致")
        result = await asyncio.to_thread(
            get_store().save, body["project"], body["expected_revision"]
        )
        return web.json_response(result)

    @routes.post(PREFIX + "/compile")
    @guarded
    async def compile(request):
        body = await request.json()
        if "shot_ids" in body:
            result = await asyncio.to_thread(compile_batch_selection, body["project"], get_store(), body["shot_ids"])
            return web.json_response(result)
        result = await asyncio.to_thread(
            compile_project, body["project"], get_store(), shot_id=body.get("shot_id")
        )
        return web.json_response(result)

    @routes.post(PREFIX + "/validate")
    @guarded
    async def validate(request):
        body = await request.json()
        return web.json_response({"project": validate_project(body["project"])})

    @routes.post(PREFIX + "/reference-boards/{board_id}")
    @guarded
    async def reference_board(request):
        from .director_reference_board import inspect, render_sheet
        body = await request.json()
        store, board_id = get_store(), request.match_info["board_id"]
        view = await asyncio.to_thread(inspect, store, body["project"], board_id)
        if "page" in body:
            png = await asyncio.to_thread(render_sheet, store, view, body["page"])
            return web.Response(body=png, content_type="image/png", headers={"Cache-Control": "no-store"})
        return web.json_response(view)

    @routes.get(PREFIX + "/reference-boards/original/{asset_id}/{sha256}")
    @guarded
    async def reference_board_original(request):
        from .director_reference_board import original_path
        path = await asyncio.to_thread(original_path, get_store(), request.match_info["asset_id"],
                                       request.match_info["sha256"])
        return web.FileResponse(path, headers={"Cache-Control": "no-store"})

    @routes.post(PREFIX + '/radar/inspect')
    @guarded
    async def radar_inspect(request):
        """Pure draft visibility; no image preprocessing, file write or queue."""
        import hashlib
        import json
        from .director_project import canonical
        from .director_radar import candidate_diagnostics, configuration_plan
        from .director_scene_continuity import FIELD as CONTINUITY_FIELD, inspect as inspect_continuity
        if request.content_length is None or request.content_length > 2 * 1024**2:
            raise ValueError('只读检查请求需要已知长度且不超过2MiB')
        body = await request.json()
        if not isinstance(body, dict) or set(body) != {'project', 'shot_id', 'base_json', 'base_sha256'}:
            raise ValueError('只读检查请求字段不正确')
        project = validate_project(body['project'])
        raw = body['base_json']
        if (not isinstance(raw, str) or len(raw.encode('utf8')) > 2 * 1024**2
                or canonical(json.loads(raw)) != canonical(project)
                or hashlib.sha256(raw.encode('utf8')).hexdigest() != body['base_sha256']):
            raise ProjectConflict('检查请求与当前草稿不一致，不应用旧报告')
        shot = next((row for row in project['doc']['shots'] if row['id'] == body['shot_id']), None)
        if shot is None:
            raise ValueError('检查镜头不存在')
        # Without a store this existing compiler does not prepare/write images.
        # Slots/timing are a plan, not observed conditioning or generated clocks.
        preview = compile_project(project, shot_id=shot['id'])
        selected = next((row for row in preview['shots'] if row['id'] == shot['id']), {})
        return web.json_response({'candidate': candidate_diagnostics(project, shot),
            'effective_config': configuration_plan(project, selected),
            'reference_slots': [{key: row.get(key) for key in ('asset_id', 'role', 'native', 'sha256')}
                                for row in selected.get('media_map', [])],
            'reference_aliases': selected.get('aliases', []), 'time_plan': selected.get('time'),
            **({'scene_continuity':inspect_continuity(project)} if CONTINUITY_FIELD in project['doc'] else {}),
            'source_time_map': None, 'compilation_errors': preview['errors'],
            'scope': 'current_draft_plan_not_actual_encoding_or_runtime_cache',
            'saved': False, 'queued': False, 'project_modified': False})

    @routes.post(PREFIX + '/radar/operate')
    @guarded
    async def radar_operate(request):
        """Pure draft operation: no save/queue/provider/model or automatic adoption."""
        from .director_project import sha
        from .director_radar import apply_operation, candidate_status, candidate_diagnostics, evidence_status, evidence_time_map
        from .director_scene_continuity import inspect as inspect_continuity
        if request.content_length is not None and request.content_length > 2 * 1024**2:
            raise ValueError('证据/规则请求超过2MiB')
        body = await request.json()
        project = validate_project(body['project'])
        base_sha = sha(project)
        if 'base_json' in body:
            import hashlib
            import json
            from .director_project import canonical
            if not isinstance(body['base_json'], str) or canonical(json.loads(body['base_json'])) != canonical(project):
                raise ProjectConflict('请求原稿 JSON 与当前项目不一致')
            base_sha = hashlib.sha256(body['base_json'].encode('utf-8')).hexdigest()
        if body.get('base_sha256') != base_sha:
            raise ProjectConflict('请求草稿身份已改变，请重新打开证据/规则面板')
        store = get_store()
        try:
            saved = await asyncio.to_thread(store.load, project['id'])
        except FileNotFoundError:
            saved = None
        if saved is not None and saved['revision'] != project['revision']:
            raise ProjectConflict('服务端项目版本已变化，当前草稿不被覆盖')
        from .director_project import referenced_assets
        for aid in referenced_assets(project):
            actual = await asyncio.to_thread(store.asset, aid, verify=True)
            client = next((row for row in project['assets'] if row['id'] == aid), {})
            if actual['sha256'] != client.get('sha256'):
                raise ValueError('素材真实字节与草稿不一致，请重新登记')
        # Evidence imported in this operation can reference a registered library
        # asset that was not previously used by the shot.
        if body['operation'] == 'evidence_import':
            from .director_radar import _packet_media, seal_packet, verify_packet_timing, verify_audio_timing
            from .director_media import source_timing
            packet = seal_packet(body['value'])
            for source in _packet_media(packet):
                actual = await asyncio.to_thread(store.asset, source['asset_id'], verify=True)
                if actual['sha256'] != source['sha256']:
                    raise ValueError('证据来源真实 SHA 不符')
            source = await asyncio.to_thread(store.asset, packet['source']['asset_id'], verify=True)
            timing = await asyncio.to_thread(source_timing, contained(store.input_root, source['server_path']))
            verify_packet_timing(packet, timing)
            if (await asyncio.to_thread(store.asset, source['id'], verify=True))['sha256'] != source['sha256']:
                raise ValueError('测量期间证据来源发生变化')
            if packet.get('audio_source'):
                audio = await asyncio.to_thread(store.asset, packet['audio_source']['asset_id'], verify=True)
                audio_timing = await asyncio.to_thread(source_timing, contained(store.input_root, audio['server_path']))
                verify_audio_timing(packet['audio_source'], audio_timing)
                if (await asyncio.to_thread(store.asset, audio['id'], verify=True))['sha256'] != audio['sha256']:
                    raise ValueError('测量期间音频证据来源发生变化')
        result = apply_operation(project, body['shot_id'], body['operation'], body['value'])
        shot = next(row for row in result['doc']['shots'] if row['id'] == body['shot_id'])
        return web.json_response({'project': result, 'evidence_status': evidence_status(result, shot),
                                  'candidate_status': candidate_status(result, shot), 'queued': False, 'saved': False,
                                  **({'scene_continuity':inspect_continuity(result)}
                                     if body['operation'] in ('continuity_update','continuity_review') else {}),
                                  'candidate_diagnostics': candidate_diagnostics(result, shot),
                                  'time_map': evidence_time_map(shot['sourceEvidence']['packet']) if shot.get('sourceEvidence') else None})

    @routes.get(PREFIX + '/radar/assets/{asset_id}/timing')
    @guarded
    async def radar_source_timing(request):
        from .director_media import source_timing
        store = get_store()
        asset = await asyncio.to_thread(store.asset, request.match_info['asset_id'], verify=True)
        if asset['kind'] != 'video':
            raise ValueError('源证据需要真实视频素材')
        timing = await asyncio.to_thread(source_timing, contained(store.input_root, asset['server_path']))
        if (await asyncio.to_thread(store.asset, asset['id'], verify=True))['sha256'] != asset['sha256']:
            raise ValueError('测量期间源视频改变')
        return web.json_response({'asset_id': asset['id'], 'sha256': asset['sha256'], **timing})

    @routes.post(PREFIX + "/export")
    @guarded
    async def export(request):
        body = await request.json()
        result = await asyncio.to_thread(
            compile_project, body["project"], get_store(), shot_id=body["shot_id"]
        )
        if not result["ready"]:
            return web.json_response(
                {
                    "error": "预检未通过，保留项目但不能导出可执行预检图",
                    "report": result,
                },
                status=422,
            )
        return web.json_response(
            {
                **export_preflight_workflow(body["project"], body["shot_id"]),
                "report": result,
            }
        )

    @routes.post(PREFIX + "/generate")
    @guarded
    async def generate(request):
        """Queue the validated D2a–D2c recipe selected by the current shot."""
        body = await request.json()
        store = get_store()
        request_id = identity(body.get("request_id") or str(uuid.uuid4()))
        async with _GENERATE_LOCK:
            result, status = await _submit_director_request_locked(
                store, body["project"], body["shot_id"],
                body.get("seed", 26091901), request_id, body.get("client_id"),
                take_operation=body.get("take_operation"),
            )
        return web.json_response(result, status=status)

    @routes.get(PREFIX + "/batch-features")
    async def batch_features(_request):
        # UI files can refresh while an old Core still has its Python modules loaded.
        # Negotiate before accepting a subset so a legacy server cannot queue all shots.
        return web.json_response({"schema": "t8.director.batch_features.v1", "selection_version": 2,
                                  "preview_take_protocol": 1})

    def _reshoot_plan(store, project, verify):
        import folder_paths
        from .director_reshoot import plan

        project = validate_project(project)
        output = folder_paths.get_output_directory()
        ids = [row["id"] for row in project["doc"]["shots"]]
        records = director_project_results(store, project["id"], shot_ids=ids, output_root=output)
        seeds = {row["id"]: row.get("seed", 26091901) for row in project["doc"]["shots"]}

        def build(sid):
            return build_director_generation_prompt({**project, "current": sid}, sid, store,
                seed=exact_generation_seed(seeds[sid]))

        return plan(project, records["results"], Path(output).resolve(), build,
                    lambda rid: director_result_snapshot(store, project["id"], rid),
                    _resolve_director_resource, verify)

    @routes.post(PREFIX + "/reshoot-plan")
    @guarded
    async def reshoot_plan(request):
        body = await request.json()
        verify = body.get("verify_weights", False)
        if type(verify) is not bool:
            raise ValueError("权重核对选项无效")
        async with _GENERATE_LOCK:
            result = await asyncio.to_thread(_reshoot_plan, get_store(), body["project"], verify)
        return web.json_response(result)

    @routes.post(PREFIX + "/batches")
    @guarded
    async def start_batch(request):
        body = await request.json()
        store = get_store()
        project = body["project"]
        batch_id = identity(body["batch_id"])
        seed = exact_generation_seed(body["seed"])
        shots, seeds = batch_selection(project, seed, body.get("shot_ids"), body.get("seed_map"))
        def same_request(existing):
            return (sha(generation_project_intent(existing["project"])) == sha(generation_project_intent(project))
                    and [item["shot_id"] for item in existing["items"]] == [shot["id"] for shot in shots]
                    and {item["shot_id"]: item["seed"] for item in existing["items"]} == seeds)
        async with _GENERATE_LOCK:
            try:
                existing = load_batch(store, batch_id)
            except FileNotFoundError:
                existing = None
            if existing is not None:
                if not same_request(existing):
                    raise ValueError("批次身份已用于不同的项目或生成配置")
                return web.json_response({"id": existing["id"], "project_id": existing["project_id"], "fingerprint": existing["fingerprint"]})
        report = await asyncio.to_thread(compile_batch_selection, project, store, [shot["id"] for shot in shots])
        if not report["ready"]:
            return web.json_response({"error": "全部生成前检查未通过", "report": report}, status=422)
        async with _GENERATE_LOCK:
            try:
                existing = load_batch(store, batch_id)
            except FileNotFoundError:
                existing = None
            if existing is not None:
                if not same_request(existing):
                    raise ValueError("批次身份已用于不同的项目或生成配置")
                return web.json_response({"id": existing["id"], "project_id": existing["project_id"], "fingerprint": existing["fingerprint"]})
            if "reshoot_guard" in body:
                guard = body["reshoot_guard"]
                if not isinstance(guard, dict) or type(guard.get("verify_weights")) is not bool:
                    raise ValueError("补拍预览凭据缺失，请重新预览")
                plan = await asyncio.to_thread(_reshoot_plan, store, project, guard["verify_weights"])
                ready = {r["shot_id"] for r in plan["rows"] if r["ready"]}
                if (plan["plan_sha256"] != guard.get("plan_sha256")
                        or not set(seeds) <= ready
                        or any(seeds[s["id"]] != exact_generation_seed(s.get("seed", 26091901)) for s in shots)):
                    raise ValueError("依赖或补拍范围已变化，请重新预览；未创建批次")
            prepared = []
            for shot in shots:
                shot_project = {**project, "current": shot["id"]}
                prepared.append(await asyncio.to_thread(
                    build_director_generation_prompt, shot_project, shot["id"],
                    store, seed=seeds[shot["id"]],
                ))
            resources = await asyncio.to_thread(
                capture_resources, store, selected_project(project, shots), prepared, _resolve_director_resource,
                evidence_context=project,
            )
            batch = create_batch(store, batch_id, project, seed, prepared, resources,
                                 shot_ids=body.get("shot_ids"), seed_map=body.get("seed_map"))
        return web.json_response({"id": batch["id"], "project_id": batch["project_id"], "fingerprint": batch["fingerprint"]})

    @routes.get(PREFIX + "/batches/{batch_id}")
    @guarded
    async def read_batch(request):
        import folder_paths

        store = get_store()
        async with _GENERATE_LOCK:
            state = await asyncio.to_thread(
                batch_status, store, request.match_info["batch_id"], director_job_status,
                folder_paths.get_output_directory(), core_epoch=_CORE_EPOCH,
            )
        return web.json_response(state)

    @routes.post(PREFIX + "/batches/{batch_id}/continue")
    @guarded
    async def continue_batch(request):
        import folder_paths

        body = await request.json()
        store = get_store()
        async with _GENERATE_LOCK:
            batch = load_batch(store, request.match_info["batch_id"])
            status = await asyncio.to_thread(
                batch_status, store, batch["id"], director_job_status,
                folder_paths.get_output_directory(), core_epoch=_CORE_EPOCH,
            )
            index = status["next_index"]
            cursor = status["next_cursor"]
            if "expected_cursor" in body and not cursor_is_current(body["expected_cursor"], cursor):
                return web.json_response({"error": "批次当前尝试已变化；没有提交其他镜头",
                                          "batch": status}, status=409)
            if index is None:
                return web.json_response({"complete": True, "batch": status})
            row = status["items"][index]
            if row["state"] != "not_submitted":
                return web.json_response({"error": "当前镜头任务尚未确认，不能重复提交", "batch": status}, status=409)
            item = batch["items"][index]
            project = {**batch["project"], "current": item["shot_id"]}
            await asyncio.to_thread(
                verify_resources, store, batch["resources"], _resolve_director_resource,
            )
            from .director_batch import record_model_digests
            attempt = attempt_generation(item, batch["project_id"])
            record_model_digests(attempt, batch["resources"])
            result, code = await _submit_director_request_locked(
                store, project, item["shot_id"], item["seed"],
                item["request_id"], body.get("client_id"), built=attempt,
            )
        return web.json_response({**result, "shot_id": item["shot_id"], "batch_id": batch["id"],
                                  "cursor": cursor}, status=code)

    @routes.post(PREFIX + "/batches/{batch_id}/retry")
    @guarded
    async def retry_batch(request):
        import folder_paths

        body = await request.json()
        if body.get("confirm_abandoned") is not True:
            raise ValueError("请明确确认弃用旧尝试，不能由刷新页面自动重试")
        store = get_store()
        async with _GENERATE_LOCK:
            state = await asyncio.to_thread(
                batch_status, store, request.match_info["batch_id"], director_job_status,
                folder_paths.get_output_directory(), core_epoch=_CORE_EPOCH,
            )
            index = state["next_index"]
            if "expected_cursor" in body and not cursor_is_current(body["expected_cursor"], state["next_cursor"]):
                return web.json_response({"error": "原尝试已变化；没有重试其他镜头",
                                          "batch": state}, status=409)
            if index is None:
                return web.json_response({"error": "批次全部完成，不可重试"}, status=409)
            row = state["items"][index]
            if not row["retry_available"]:
                return web.json_response({"error": "旧任务仍在当前 Core 中或提交状态未确认；不能重试", "batch": state}, status=409)
            batch = retry_batch_item(store, state["id"], index)
        return web.json_response({"batch_id": batch["id"], "index": index,
                                  "attempt": batch["items"][index]["attempt"],
                                  "previous_request_ids": batch["items"][index]["previous_request_ids"],
                                  "cursor": batch_cursor(batch, index)})

    def d3_seed(body):
        if "seed" in body:
            return exact_generation_seed(body["seed"])
        shots = body["project"]["doc"]["shots"]
        shot = next((row for row in shots if row["id"] == body["shot_id"]), {})
        seed = shot.get("seed")
        return exact_generation_seed(26091901 if seed is None else seed)

    @routes.post(PREFIX + "/d3/compile")
    @guarded
    async def d3_compile(request):
        """Compile the selected D3 graph without submitting it to Core."""
        body = await request.json()
        built = await asyncio.to_thread(
            build_director_generation_prompt,
            body["project"],
            body["shot_id"],
            get_store(),
            seed=d3_seed(body),
        )
        return web.json_response(
            {
                "schema": "t8.minimax_h3.director_d3_compiled_graph.v1",
                "recipe": built["recipe"],
                "d3_routes": built.get("d3_routes", []),
                "seed": built["seed"],
                "nodes": {
                    str(node_id): {
                        "class_type": node.get("class_type"),
                        "inputs": node.get("inputs", {}),
                    }
                    for node_id, node in built["prompt"].items()
                },
                "report": built["report"],
                "warning": "只编译图，不排队、不加载模型、不代表 GPU 或感知质量通过。",
            }
        )

    @routes.post(PREFIX + "/d3/editable-split-workflow")
    @guarded
    async def d3_editable_split_workflow(request):
        """Export an editable copy; never mutate the project or Core queue."""
        body = await request.json()
        result = await asyncio.to_thread(
            export_director_split_workflow,
            body["project"], body["shot_id"], get_store(),
            seed=d3_seed(body),
        )
        return web.json_response(result)

    @routes.get(PREFIX + "/jobs/{prompt_id}")
    @guarded
    async def job(request):
        store = get_store()
        await asyncio.to_thread(prime_request_index, store)
        async with _GENERATE_LOCK:
            observed = await asyncio.to_thread(
                _observe_director_job, store, request.match_info["prompt_id"],
            )
        return web.json_response(observed)

    @routes.post(PREFIX + "/results/{project_id}")
    @routes.get(PREFIX + "/results/{project_id}")
    @guarded
    async def results(request):
        import folder_paths

        # One complete list keeps the legacy eight-character ownership test
        # meaningful even for projects larger than an HTTP request line.
        if request.method == "POST":
            body = await request.json()
            if not isinstance(body, dict) or not isinstance(body.get("shot_ids"), list):
                raise ValueError("请提供镜头 ID 列表")
            shot_ids = body["shot_ids"]
        else:
            shot_ids = request.query.getall("shot", [])
        shot_ids = list(dict.fromkeys(identity(item) for item in shot_ids))
        store = get_store()
        await asyncio.to_thread(prime_request_index, store)
        async with _GENERATE_LOCK:
            records = await asyncio.to_thread(
                director_project_results, store, request.match_info["project_id"],
                shot_ids=shot_ids, output_root=folder_paths.get_output_directory(),
            )
        return web.json_response(records)

    @routes.post(PREFIX + "/films/prepare")
    @guarded
    async def prepare_film_route(request):
        import folder_paths
        from .director_film import prepare_film

        body = await request.json()
        project = validate_project(body['project'])
        store = get_store()
        output = folder_paths.get_output_directory()
        async with _GENERATE_LOCK:
            records = await asyncio.to_thread(director_project_results, store, project['id'],
                                            shot_ids=[shot['id'] for shot in project['doc']['shots']], output_root=output)
        # Hashing/copying/decoding does not hold the generation submission lock.
        result = await asyncio.to_thread(prepare_film, store, project, records['results'], output)
        return web.json_response(result)

    @routes.post(PREFIX + "/transitions/prepare")
    @guarded
    async def prepare_transition_route(request):
        import folder_paths
        from .director_transition import prepare_transition, transition_pair

        body = await request.json()
        project = validate_project(body["project"])
        left, right = transition_pair(project, body["active_id"])
        store, output = get_store(), folder_paths.get_output_directory()
        async with _GENERATE_LOCK:
            results = await asyncio.to_thread(director_project_results, store, project["id"],
                                              shot_ids=[left["id"], right["id"]], output_root=output)
        # CPU preparation only. No save, queue or model call.
        pair = await asyncio.to_thread(prepare_transition, store, project, body["active_id"], results["results"], output)
        return web.json_response(pair)

    @routes.post(PREFIX + '/bundles/prepare')
    @guarded
    async def bundle_prepare_route(request):
        import folder_paths
        from .director_bundle import prepare_bundle
        body = await request.json()
        project = validate_project(body['project'])
        store, output = get_store(), folder_paths.get_output_directory()
        async with _GENERATE_LOCK:
            records = await asyncio.to_thread(director_project_results, store, project['id'],
                                             shot_ids=[shot['id'] for shot in project['doc']['shots']], output_root=output)
        result = await asyncio.to_thread(prepare_bundle, store, project, records['results'], output,
                                         body.get('include_results', True), include_radar=body.get('include_radar', False))
        return web.json_response(result)

    @routes.post(PREFIX + '/bundles/{project_id}/{bundle_id}/build')
    @guarded
    async def bundle_build_route(request):
        from .director_bundle import build_bundle
        if (await request.json()).get('confirm_contents') is not True:
            raise ValueError('请先确认工程包媒体清单及私人内容')
        path = await asyncio.to_thread(build_bundle, get_store(), request.match_info['project_id'], request.match_info['bundle_id'])
        return web.json_response({'ready': True, 'bytes': path.stat().st_size})

    @routes.get(PREFIX + '/bundles/{project_id}/{bundle_id}/file')
    @guarded
    async def bundle_download_route(request):
        from .director_bundle import build_bundle
        store = get_store()
        # Download is read-only: an unbuilt package must be explicitly confirmed first.
        path = contained(store.root, f"bundle_exports/{identity(request.match_info['bundle_id'])}.zip")
        if not path.is_file():
            raise ValueError('工程包尚未确认生成')
        path = await asyncio.to_thread(build_bundle, store, request.match_info['project_id'], request.match_info['bundle_id'])
        return web.FileResponse(path, headers={'Content-Disposition': 'attachment; filename="director-project.zip"'})

    @routes.post(PREFIX + '/bundle-imports')
    @guarded
    async def bundle_upload_route(request):
        from .director_bundle import MAX_BYTES, MAX_JSON, inspect_bundle
        store = get_store()
        reader = await request.multipart()
        part = await reader.next()
        if part is None or part.name != 'file' or not part.filename or not part.filename.lower().endswith('.zip'):
            raise ValueError('请选择导演台工程ZIP文件')
        upload_id = str(uuid.uuid4())
        path = contained(store.root, f'bundle_imports/{upload_id}.zip')
        path.parent.mkdir(parents=True, exist_ok=True)
        size = 0
        try:
            with path.open('xb') as stream:
                while chunk := await part.read_chunk(1024**2):
                    size += len(chunk)
                    if size > MAX_BYTES+MAX_JSON+4*1024**2:
                        raise ValueError('工程ZIP上传超过20GiB上限')
                    await asyncio.to_thread(stream.write, chunk)
            result = await asyncio.to_thread(inspect_bundle, store, upload_id)
            return web.json_response(result)
        except BaseException:
            # Remove only this request's incomplete/rejected upload, never existing projects.
            path.unlink(missing_ok=True)
            raise

    @routes.post(PREFIX + '/bundle-imports/{upload_id}/apply')
    @guarded
    async def bundle_import_route(request):
        import folder_paths
        from .director_bundle import import_bundle
        body = await request.json()
        if body.get('confirm_new_project') is not True:
            raise ValueError('请确认以全新工程导入')
        result = await asyncio.to_thread(import_bundle, get_store(), folder_paths.get_output_directory(),
                                         request.match_info['upload_id'], body['new_project_id'])
        return web.json_response(result)

    @routes.get(PREFIX + '/bundle-imports/{upload_id}')
    @guarded
    async def bundle_import_preview_route(request):
        from .director_bundle import import_preview
        result = await asyncio.to_thread(import_preview, get_store(), request.match_info['upload_id'])
        return web.json_response(result)

    @routes.get(PREFIX + "/films/{project_id}/{film_id}")
    @guarded
    async def film_manifest(request):
        from .director_film import load_film
        result = await asyncio.to_thread(load_film, get_store(), request.match_info['project_id'], request.match_info['film_id'])
        return web.json_response(result)

    @routes.post(PREFIX + "/films/{project_id}/{film_id}/repair-notes")
    @guarded
    async def create_film_repair_note(request):
        from .director_film import save_repair_note
        body = await request.json()
        note = await asyncio.to_thread(save_repair_note, get_store(), request.match_info['project_id'],
                                       request.match_info['film_id'], body)
        return web.json_response(note, status=201)

    @routes.get(PREFIX + "/films/{project_id}/{film_id}/repair-notes")
    @guarded
    async def list_film_repair_notes(request):
        from .director_film import read_repair_notes
        return web.json_response(await asyncio.to_thread(read_repair_notes, get_store(),
                                 request.match_info['project_id'], request.match_info['film_id']))

    @routes.post(PREFIX + '/films/{project_id}/{film_id}/rhythm')
    @guarded
    async def film_rhythm_route(request):
        from .director_rhythm_film import operate
        args=request.match_info
        return web.json_response(await asyncio.to_thread(
            operate,get_store(),args['project_id'],args['film_id'],await request.json()))

    mix_analysis_path = PREFIX + '/films/{project_id}/{film_id}/mix/{analysis_id}'
    mix_render_path = mix_analysis_path + '/renders/{render_id}'

    def mix_ids(request, render=False):
        fields = ('project_id','film_id','analysis_id','render_id') if render else ('project_id','film_id','analysis_id')
        return tuple(identity(request.match_info[key]) for key in fields)

    async def timed_mix(request, operation, phase):
        # Keep diagnostics outside the signed analysis/render receipts. Time in
        # the worker includes any PCM cache wait, decoding and file writes.
        args = (get_store(), *mix_ids(request, phase == 'render'), await request.json())
        submitted = time.perf_counter()

        def work():
            started = time.perf_counter()
            value = operation(*args)
            return value, (started - submitted) * 1000, (time.perf_counter() - started) * 1000

        value, queued, elapsed = await asyncio.to_thread(work)
        return web.json_response(value, headers={
            'Server-Timing': f't8_queue;dur={queued:.1f}, t8_{phase};dur={elapsed:.1f}'
        })

    @routes.post(mix_analysis_path)
    @guarded
    async def prepare_mix_route(request):
        from .director_mix_film import prepare
        return await timed_mix(request, prepare, 'analyze')

    @routes.post(mix_render_path)
    @guarded
    async def render_mix_route(request):
        from .director_mix_film import render
        return await timed_mix(request, render, 'render')

    @routes.get(mix_render_path+'/wav')
    @guarded
    async def mix_wav_route(request):
        from .director_mix_film import rendered_file
        row, audio = await asyncio.to_thread(rendered_file,get_store(),*mix_ids(request,True))
        return web.FileResponse(audio, headers={'Content-Type':'audio/wav',
                                'Content-Disposition': 'inline; filename="director-mix.wav"',
                                'X-T8-PCM-SHA256':row['pcm_sha256']})

    dialogue_plan_path = PREFIX + '/films/{project_id}/{film_id}/dialogue/{plan_id}'
    dialogue_take_path = dialogue_plan_path + '/{take_id}'

    def dialogue_ids(request, *extra):
        return tuple(request.match_info[key] for key in ('project_id', 'film_id', 'plan_id', *extra))

    @routes.post(dialogue_plan_path)
    @guarded
    async def prepare_dialogue_route(request):
        from .director_dialogue import prepare
        return web.json_response(await asyncio.to_thread(prepare, get_store(), *dialogue_ids(request),
                                                         await request.json()), status=201)

    @routes.get(dialogue_plan_path)
    @guarded
    async def load_dialogue_route(request):
        from .director_dialogue import load_plan
        return web.json_response(await asyncio.to_thread(load_plan, get_store(), *dialogue_ids(request)))

    @routes.post(dialogue_take_path)
    @guarded
    async def render_dialogue_route(request):
        from .director_dialogue import perform
        return web.json_response(await asyncio.to_thread(perform, get_store(), *dialogue_ids(request, 'take_id'),
                                                         await request.json()), status=201)

    @routes.get(dialogue_take_path)
    @guarded
    async def load_dialogue_take_route(request):
        from .director_dialogue import take
        return web.json_response(await asyncio.to_thread(take, get_store(), *dialogue_ids(request, 'take_id')))

    @routes.get(dialogue_take_path + '/media')
    @guarded
    async def dialogue_media_route(request):
        from .director_dialogue import media_file
        path = await asyncio.to_thread(media_file, get_store(), *dialogue_ids(request, 'take_id'))
        return web.FileResponse(path)

    @routes.get(PREFIX + "/films/{project_id}/{film_id}/media/{index}")
    @guarded
    async def film_media_route(request):
        from .director_film import film_media
        path = await asyncio.to_thread(film_media, get_store(), request.match_info['project_id'],
                                       request.match_info['film_id'], int(request.match_info['index']))
        return web.FileResponse(path)

    @routes.post(PREFIX + "/films/{project_id}/{film_id}/frames")
    @guarded
    async def film_frame_route(request):
        from .director_frame import extract_frame
        body = await request.json()
        result = await asyncio.to_thread(extract_frame, get_store(), request.match_info['project_id'],
                                         request.match_info['film_id'], body['index'], body['frame'])
        return web.json_response(result)

    @routes.get(PREFIX + "/films/{project_id}/{film_id}/mask-frames/{index}/{frame}")
    @guarded
    async def mask_author_frame_route(request):
        from .director_mask_author import preview_frame
        info = request.match_info
        result = await asyncio.to_thread(preview_frame, get_store(), info['project_id'], info['film_id'],
                                         int(info['index']), int(info['frame']))
        return web.json_response(result)

    @routes.get(PREFIX + "/films/{project_id}/{film_id}/masks/{index}/{author_id}")
    @guarded
    async def mask_author_load_route(request):
        from .director_mask_author import load_author
        info = request.match_info
        result = await asyncio.to_thread(load_author, get_store(), info['project_id'], info['film_id'],
                                         int(info['index']), info['author_id'])
        return web.json_response(result)

    @routes.post(PREFIX + "/films/{project_id}/{film_id}/masks/{index}/{author_id}")
    @guarded
    async def mask_author_save_route(request):
        from .director_mask_author import save_author
        info = request.match_info
        body = await request.json()
        result = await asyncio.to_thread(save_author, get_store(), info['project_id'], info['film_id'],
                                         int(info['index']), info['author_id'], body)
        return web.json_response(result)

    @routes.post(PREFIX + "/films/{project_id}/{film_id}/masks/{index}/{author_id}/export")
    @guarded
    async def mask_author_export_route(request):
        from .director_mask_author import export_author
        from .director_project import file_sha
        info = request.match_info
        path = await asyncio.to_thread(export_author, get_store(), info['project_id'], info['film_id'],
                                       int(info['index']), info['author_id'])
        receipt = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        return web.json_response({'ready': True, 'sha256': await asyncio.to_thread(file_sha, path),
                                  'author_sha256': receipt['author_sha256']})

    @routes.get(PREFIX + "/films/{project_id}/{film_id}/masks/{index}/{author_id}/file")
    @guarded
    async def mask_author_download_route(request):
        from .director_mask_author import export_file
        info = request.match_info
        path = await asyncio.to_thread(export_file, get_store(), info['project_id'], info['film_id'],
                                       int(info['index']), info['author_id'], request.query.get('sha'))
        return web.FileResponse(path, headers={'Content-Disposition': 'attachment; filename="frame-masks.zip"'})

    mask_track_path = PREFIX+'/films/{project_id}/{film_id}/masks/{index}/{author_id}/propagation'

    def track_args(request):
        info = request.match_info
        return get_store(),info['project_id'],info['film_id'],int(info['index']),info['author_id']

    @routes.get(PREFIX+'/mask-propagation/models')
    @guarded
    async def mask_track_models(request):
        from .director_mask_tracking import available_models
        return web.json_response(await asyncio.to_thread(available_models))

    @routes.get(mask_track_path)
    @guarded
    async def mask_track_latest(request):
        from .director_mask_tracking import latest
        return web.json_response(await asyncio.to_thread(latest,*track_args(request)))

    @routes.post(mask_track_path+'/{run_id}')
    @guarded
    async def mask_track_start(request):
        from .director_mask_tracking import propagate
        return web.json_response(await asyncio.to_thread(propagate,*track_args(request),request.match_info['run_id'],
                                                         await request.json()),status=201)

    @routes.get(mask_track_path+'/{run_id}/frames/{frame}')
    @guarded
    async def mask_track_frame(request):
        from .director_mask_tracking import suggestion
        return web.json_response(await asyncio.to_thread(suggestion,*track_args(request),request.match_info['run_id'],
                                                         int(request.match_info['frame'])))

    @routes.get(mask_track_path+'/{run_id}/file')
    @guarded
    async def mask_track_file(request):
        from .director_mask_tracking import download
        path = await asyncio.to_thread(download,*track_args(request),request.match_info['run_id'])
        return web.FileResponse(path,headers={'Content-Disposition':'attachment; filename="propagated-masks.zip"'})

    @routes.get(PREFIX + "/caption-asr/models")
    @guarded
    async def caption_asr_models(request):
        from .director_caption_asr import model_catalog
        return web.json_response(await asyncio.to_thread(model_catalog))

    @routes.post(PREFIX + "/films/{project_id}/{film_id}/captions/asr/{job_id}")
    @guarded
    async def caption_asr_start(request):
        from .director_caption_asr import reserve_asr, run_asr, interrupt_asr
        body = await request.json()
        args = tuple(identity(request.match_info[key]) for key in ('project_id', 'film_id', 'job_id'))
        store = get_store()
        async with _FILM_ASR_LOCK:
            job, created = await asyncio.to_thread(reserve_asr, store, *args, body)
            if created:
                async def work():
                    failure = None
                    try:
                        await asyncio.to_thread(run_asr, store, *args)
                        return None
                    except asyncio.CancelledError:
                        from .director_caption_asr import cancel_asr
                        # to_thread cancellation alone cannot stop native code.
                        # Persist cancellation so its owned process is reaped.
                        cancel_asr(store, *args)
                        raise
                    except Exception as error:
                        failure = {'state': 'error', 'error': str(error), 'status_persisted': False}
                        return failure
                    finally:
                        if failure is None:
                            _FILM_ASR_TASKS.pop(args[2], None)
                _FILM_ASR_TASKS[args[2]] = asyncio.create_task(work())
            elif job['state'] in {'queued', 'running'} and args[2] not in _FILM_ASR_TASKS:
                job = await asyncio.to_thread(interrupt_asr, store, *args)
        return web.json_response(job, status=202 if created else 200)

    @routes.get(PREFIX + "/films/{project_id}/{film_id}/captions/asr/{job_id}")
    @guarded
    async def caption_asr_progress(request):
        from .director_caption_asr import asr_status, recognized_track, interrupt_asr
        args = tuple(request.match_info[key] for key in ('project_id', 'film_id', 'job_id'))
        store = get_store()
        job = await asyncio.to_thread(asr_status, store, *args)
        task = _FILM_ASR_TASKS.get(args[2])
        if job['state'] in {'queued', 'running'}:
            if task is None or task.cancelled():
                job = await asyncio.to_thread(interrupt_asr, store, *args)
            elif task.done():
                failure = task.result()
                if isinstance(failure, dict):
                    job = {**job, **failure}
        if job['state'] == 'success':
            job = {**job, **await asyncio.to_thread(recognized_track, store, *args)}
        return web.json_response(job)

    @routes.post(PREFIX + "/films/{project_id}/{film_id}/captions/asr/{job_id}/cancel")
    @guarded
    async def caption_asr_cancel(request):
        from .director_caption_asr import cancel_asr
        args = tuple(request.match_info[key] for key in ('project_id', 'film_id', 'job_id'))
        return web.json_response(await asyncio.to_thread(cancel_asr, get_store(), *args))

    @routes.post(PREFIX + "/films/{project_id}/{film_id}/captions/speech-track")
    @guarded
    async def film_caption_speech_track(request):
        from .director_captions import INPUT_SCHEMA, _compile, track_from_speech_report
        from .director_film import load_film
        body = await request.json()
        def prepare_track():
            film = load_film(get_store(), request.match_info['project_id'], request.match_info['film_id'])
            entry = next((entry for entry in film['entries'] if entry['shot_id'] == body['shot_id']), None)
            if entry is None:
                raise ValueError('请选择冻结整片中的镜头')
            track = track_from_speech_report(entry, body['report'], confirmed_media_match=body.get('confirm_media_match'))
            _compile(film, {'schema': INPUT_SCHEMA, 'film_sha256': film['sha256'], 'tracks': [track]})
            return track
        return web.json_response(await asyncio.to_thread(prepare_track))

    @routes.post(PREFIX + "/films/{project_id}/{film_id}/captions/reopen")
    @guarded
    async def film_caption_reopen(request):
        from .director_captions import reopen_draft
        return web.json_response(await asyncio.to_thread(reopen_draft,get_store(),request.match_info['project_id'],
                                                        request.match_info['film_id'],await request.json()))

    @routes.post(PREFIX + "/films/{project_id}/{film_id}/captions/{caption_id}")
    @guarded
    async def film_caption_prepare(request):
        from .director_captions import prepare_captions
        body = await request.json()
        result, created = await asyncio.to_thread(
            prepare_captions, get_store(),
            *(request.match_info[key] for key in ('project_id', 'film_id', 'caption_id')), body,
        )
        return web.json_response(result, status=201 if created else 200)

    @routes.get(PREFIX + "/films/{project_id}/{film_id}/captions/{caption_id}")
    @guarded
    async def film_caption_manifest(request):
        from .director_captions import load_captions
        result = await asyncio.to_thread(
            load_captions, get_store(),
            *(request.match_info[key] for key in ('project_id', 'film_id', 'caption_id')),
        )
        return web.json_response(result)

    @routes.get(PREFIX + "/films/{project_id}/{film_id}/captions/{caption_id}/file/{format}")
    @guarded
    async def film_caption_download(request):
        from .director_captions import caption_file
        format = request.match_info['format']
        path = await asyncio.to_thread(
            caption_file, get_store(),
            *(request.match_info[key] for key in ('project_id', 'film_id', 'caption_id')), format,
        )
        suffix = path.suffix[1:]
        mime = 'text/vtt' if suffix == 'vtt' else 'application/x-subrip'
        return web.FileResponse(path, headers={
            'Content-Type': mime + '; charset=utf-8',
            'Content-Disposition': f'attachment; filename="director-{path.name}"',
        })

    @routes.post(PREFIX + "/films/{project_id}/{film_id}/lut")
    @guarded
    async def film_lut_upload(request):
        from .director_film import load_film
        from .director_film_lut import MAX_UPLOAD, register_cube
        store = get_store()
        owner, film_id = (identity(request.match_info[key]) for key in ('project_id','film_id'))
        await asyncio.to_thread(load_film,store,owner,film_id)
        if request.content_length is not None and request.content_length > MAX_UPLOAD:
            raise ValueError('LUT .cube 不得超过 16 MiB')
        data = bytearray()
        async for chunk in request.content.iter_chunked(65536):
            data.extend(chunk)
            if len(data) > MAX_UPLOAD:
                raise ValueError('LUT .cube 不得超过 16 MiB')
        result = await asyncio.to_thread(register_cube,store,owner,bytes(data))
        return web.json_response(result)

    @routes.post(PREFIX + "/films/{project_id}/{film_id}/lut/preview")
    @guarded
    async def film_lut_preview(request):
        from .director_film_export import lut_preview
        options = await request.json()
        owner, film_id = (identity(request.match_info[key]) for key in ('project_id','film_id'))
        png = await asyncio.to_thread(lut_preview,get_store(),owner,film_id,options)
        return web.Response(body=png,content_type='image/png',headers={'Cache-Control':'no-store'})

    @routes.post(PREFIX + "/films/{project_id}/{film_id}/exports/{job_id}")
    @guarded
    async def film_export_start(request):
        from .director_film_export import reserve_export, run_export
        body = await request.json()
        owner, film_id, job_id = (identity(request.match_info[key]) for key in ('project_id', 'film_id', 'job_id'))
        store = get_store()
        async with _FILM_EXPORT_LOCK:
            exists = contained(store.root, f'film_exports/{job_id}.json').exists()
            if not exists and any(not task.done() for task in _FILM_EXPORT_TASKS.values()):
                raise ValueError('已有整片导出在运行，请等它完成后再导出；没有提交重复编码')
            job, created = await asyncio.to_thread(reserve_export, store, owner, film_id, job_id, body)
            if created:
                async def work():
                    failure = None
                    try:
                        await asyncio.to_thread(run_export, store, owner, film_id, job_id)
                    except Exception as error:
                        # A failed final JSON write cannot record its own error.
                        # Retain only a small result on this completed task, not
                        # an exception/traceback; GET still validates disk identity.
                        failure = {'state': 'error', 'error': str(error), 'status_persisted': False}
                        return failure
                    finally:
                        if failure is None:
                            _FILM_EXPORT_TASKS.pop(job_id, None)
                _FILM_EXPORT_TASKS[job_id] = asyncio.create_task(work())
        return web.json_response(job)

    @routes.get(PREFIX + "/films/{project_id}/{film_id}/exports/{job_id}")
    @guarded
    async def film_export_progress(request):
        from .director_film_export import export_status
        args = tuple(request.match_info[key] for key in ('project_id', 'film_id', 'job_id'))
        job = await asyncio.to_thread(export_status, get_store(), *args)
        if job['state'] in {'queued', 'running'}:
            task = _FILM_EXPORT_TASKS.get(args[2])
            if task is None or task.cancelled():
                job = {**job, 'state': 'interrupted', 'error': 'Core 已重启或导出进程不在当前实例；未自动重新编码，请明确另起导出。'}
            elif task.done():
                failure = task.result()
                if isinstance(failure, dict) and failure.get('state') == 'error':
                    job = {**job, 'state': 'error', 'error': failure['error'], 'status_persisted': False}
        return web.json_response(job)

    @routes.get(PREFIX + "/films/{project_id}/{film_id}/exports/{job_id}/file")
    @guarded
    async def film_export_download(request):
        from .director_film_export import export_file
        path = await asyncio.to_thread(export_file, get_store(), *(request.match_info[key] for key in ('project_id', 'film_id', 'job_id')))
        name = 'director-editorial.zip' if path.suffix == '.zip' else 'director-film.mp4'
        return web.FileResponse(path, headers={'Content-Disposition': f'attachment; filename="{name}"'})

    @routes.get(PREFIX + "/snapshots/{project_id}/{request_id}")
    @guarded
    async def generation_snapshot(request):
        result = await asyncio.to_thread(
            director_result_snapshot, get_store(), request.match_info["project_id"],
            request.match_info["request_id"],
        )
        return web.json_response(result)

    @routes.post(PREFIX + "/snapshots/{project_id}/{request_id}/copy")
    @guarded
    async def copy_version(request):
        body = await request.json()
        result = await asyncio.to_thread(copy_version_project, get_store(), request.match_info['project_id'],
                                         request.match_info['request_id'], body['new_project_id'])
        return web.json_response(result)

    @routes.post(PREFIX + "/external-takes/conversion-preview")
    @guarded
    async def external_conversion_preview(request):
        from .director_external import conversion_preview
        body = await request.json()
        if not isinstance(body, dict) or set(body) - {"video_index"} != {"project_id", "asset_id"}:
            raise ValueError("转换预览只接收已保存项目、视频素材及可选画轨索引。")
        return web.json_response(await asyncio.to_thread(
            conversion_preview, get_store(), body["project_id"], body["asset_id"], body.get("video_index")))

    @routes.post(PREFIX + "/external-takes/conversion-reference")
    @guarded
    async def external_reference_copy(request):
        from .director_external import conversion_reference
        body = await request.json()
        if not isinstance(body, dict) or set(body) != {"project_id", "asset_id", "conversion"}:
            raise ValueError("另存参考副本需要已保存项目、视频素材及明确的转换选择。")
        return web.json_response(await asyncio.to_thread(
            conversion_reference, get_store(), body["project_id"], body["asset_id"], body["conversion"]))

    @routes.get(PREFIX + "/external-takes/{project_id}/{take_id}/frame-map")
    @guarded
    async def external_conversion_frame_map(request):
        from .director_external import conversion_map_file
        import folder_paths
        mapping = await asyncio.to_thread(conversion_map_file, get_store(), request.match_info["project_id"],
                                          request.match_info["take_id"], folder_paths.get_output_directory())
        return web.FileResponse(mapping, headers={"Content-Disposition": 'attachment; filename="source-frame-map.jsonl"'})

    @routes.post(PREFIX + "/external-takes/{project_id}/{take_id}/withdraw")
    @guarded
    async def external_conversion_withdraw(request):
        from .director_external import withdraw_conversion
        body = await request.json()
        if not isinstance(body, dict) or set(body) != {"receipt_sha256"}:
            raise ValueError("撤回转换件需要选择该版本的保存回执。")
        return web.json_response(await asyncio.to_thread(
            withdraw_conversion, get_store(), request.match_info["project_id"], request.match_info["take_id"],
            body["receipt_sha256"]))

    @routes.post(PREFIX + "/external-takes")
    @guarded
    async def register_external(request):
        from .director_external import browser_project_sha, register_external_take, registration_absent
        import folder_paths
        if request.content_length is not None and request.content_length > 2 * 1024**2:
            raise ValueError('外片登记请求超过2MiB')
        body = await request.json()
        fields = {'project', 'shot_id', 'asset_id', 'take_id', 'label', 'provenance_category'}
        if not isinstance(body, dict) or set(body) not in (fields, fields | {'conversion'}):
            raise ValueError('外片登记字段不完整，不接受模型/seed等虚构生成配置')
        project = validate_project(body['project'])
        store, output_root = get_store(), folder_paths.get_output_directory()
        value = {key: body[key] for key in set(body) - {'project'}}
        value.update(project_id=project['id'], expected_revision=project['revision'], project_sha256=browser_project_sha(project))
        try:
            result = await asyncio.to_thread(register_external_take, store, value, output_root)
        except (ValueError, OSError) as error:
            absent = await asyncio.to_thread(registration_absent, store, project['id'], value['take_id'], output_root)
            return web.json_response({'error': str(error), 'registration_state': 'not_registered' if absent else 'unknown_or_registered'},
                                     status=409 if isinstance(error, ProjectConflict) else 400)
        return web.json_response(result)

    @routes.post(PREFIX + "/jobs/{prompt_id}/cancel")
    @guarded
    async def cancel(request):
        prompt_id = identity(request.match_info["prompt_id"])
        async with _GENERATE_LOCK:
            match = _director_prompt_receipt(get_store(), prompt_id)
            if match is None:
                return web.json_response({"error": "没有可核对的导演台任务回执；未取消任何任务"}, status=409)
            if match[1].get("terminal") is not None:
                return web.json_response({"prompt_id": prompt_id, "deleted_from_queue": False,
                                          "interrupted": False, "receipt_recorded": True})
            result = cancel_director_prompt(prompt_id)
            if result["deleted_from_queue"]:
                result["receipt_recorded"] = _record_deleted_queue_receipt(get_store(), prompt_id)
        return web.json_response(result)

    @routes.post(PREFIX + "/assets/reconnect/inspect")
    @guarded
    async def inspect_asset_reconnect(request):
        """Inspect only the selected project slot and an explicitly selected upload."""
        body = await request.json()
        result = await asyncio.to_thread(inspect_reconnection, body["project"], body["old_id"],
                                         body["uploaded"], get_store())
        return web.json_response(result)

    @routes.post(PREFIX + "/assets")
    @guarded
    async def upload(request):
        store = get_store()
        reader = await request.multipart()
        part = await reader.next()
        if part is None or part.name != "file" or not part.filename:
            raise ValueError("上传必须包含 file")
        asset_id = str(uuid.uuid4())
        suffix = Path(part.filename).suffix.lower()
        if suffix not in {
            ".png",
            ".jpg",
            ".jpeg",
            ".webp",
            ".bmp",
            ".gif",
            ".mp4",
            ".mov",
            ".mkv",
            ".webm",
            ".wav",
            ".mp3",
            ".flac",
            ".ogg",
            ".m4a",
            ".aac",
        }:
            raise ValueError("请选择标准图片、视频或音频文件")
        path = contained(store.input_root, f"t8_director/{asset_id}/source{suffix}")
        path.parent.mkdir(parents=True, exist_ok=False)
        size = 0
        try:
            with path.open("xb") as stream:
                while chunk := await part.read_chunk(1024 * 1024):
                    size += len(chunk)
                    if size > 1024 * 1024 * 1024:
                        raise ValueError(
                            "单素材上传上限1GiB，请分段或压缩后重试；未截断保存"
                        )
                    await asyncio.to_thread(stream.write, chunk)
            asset = await asyncio.to_thread(
                store.register_asset, path, asset_id, part.filename
            )
            return web.json_response(asset, status=201)
        except BaseException:
            path.unlink(missing_ok=True)  # Only this incomplete, server-created upload.
            path.parent.rmdir()
            raise

    @routes.get(PREFIX + "/assets/{asset_id}")
    @guarded
    async def asset(request):
        store = get_store()
        asset = await asyncio.to_thread(store.asset, request.match_info["asset_id"])
        return web.FileResponse(contained(store.input_root, asset["server_path"]))

    @routes.get(PREFIX + "/assets/{asset_id}/input-preview")
    @guarded
    async def input_preview(request):
        store = get_store()
        prepared = await asyncio.to_thread(
            store.prepare_image,
            request.match_info["asset_id"],
            int(request.query["width"]),
            int(request.query["height"]),
        )
        return web.FileResponse(contained(store.input_root, prepared["server_path"]))

    @routes.get(PREFIX + "/ui")
    async def ui(_request):
        return web.FileResponse(
            Path(__file__).resolve().parents[1] / "web" / "director" / "index.html"
        )

    @routes.get(PREFIX + "/session.mjs")
    async def session(_request):
        return web.FileResponse(
            Path(__file__).resolve().parents[1] / "web" / "director" / "session.mjs"
        )

    @routes.get(PREFIX + "/ui-modules/{name}")
    async def ui_module(request):
        # Stable same-origin module base, independent of custom-node folder name.
        # Do not reuse /assets: that namespace belongs to user input assets.
        name = request.match_info["name"]
        if name not in _DIRECTOR_UI_MODULES:
            raise web.HTTPNotFound()
        root = Path(__file__).resolve().parents[1] / "web" / "director"
        path = root / name
        if path.is_symlink() or not path.is_file() or path.resolve().parent != root.resolve():
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    @routes.get(PREFIX + "/sampling_ui.mjs")
    async def sampling_ui(_request):
        return web.FileResponse(
            Path(__file__).resolve().parents[1] / "web" / "director" / "sampling_ui.mjs"
        )

    @routes.get(PREFIX + "/radar_state.mjs")
    async def radar_state(_request):
        # session.mjs is also served at PREFIX, so its static relative import
        # must resolve here as well as under Core's /extensions directory.
        return web.FileResponse(
            Path(__file__).resolve().parents[1] / "web" / "director" / "radar_state.mjs"
        )

    @routes.get(PREFIX + "/candidate_diagnostics.mjs")
    async def candidate_diagnostics_module(_request):
        return web.FileResponse(Path(__file__).resolve().parents[1] / "web/director/candidate_diagnostics.mjs")

    @routes.get(PREFIX + "/content_hash.mjs")
    async def content_hash_module(_request):
        return web.FileResponse(Path(__file__).resolve().parents[1] / "web/director/content_hash.mjs")

    @routes.get(PREFIX + "/keyframes_state.mjs")
    async def keyframes_state(_request):
        # session.mjs is served both at PREFIX and under /ui-modules/.
        return web.FileResponse(
            Path(__file__).resolve().parents[1] / "web" / "director" / "keyframes_state.mjs"
        )

    @routes.get(PREFIX + "/control_state.mjs")
    async def control_state(_request):
        # session/radar_state are also served directly at PREFIX, not only
        # /ui-modules. Their relative dependency must work on a cold browser.
        return web.FileResponse(Path(__file__).resolve().parents[1] / "web/director/control_state.mjs")

    @routes.get(PREFIX + "/default")
    async def default(_request):
        return web.json_response(new_project())

    @routes.get(PREFIX + "/capabilities")
    @guarded
    async def capabilities(_request):
        """Report D3 native entry points without pretending to queue them."""
        import nodes

        return web.json_response(
            inspect_director_capabilities(nodes.NODE_CLASS_MAPPINGS.keys())
        )

    @routes.get(PREFIX + "/models")
    @guarded
    async def models(_request):
        """Return only installed H3-compatible models for the Director selectors."""
        return web.json_response(await asyncio.to_thread(director_model_catalog))

    @routes.post(PREFIX + "/model-recipe/paths")
    @guarded
    async def check_model_paths(request):
        from .model_path_check import check_model_references

        if request.content_length is None or not 0 < request.content_length <= 2 * 1024 * 1024:
            raise ValueError("Expected a bounded batch of saved model references")
        return web.json_response(await asyncio.to_thread(check_model_references, await request.json()))

    @routes.post(PREFIX + "/model-recipe/inspect")
    @guarded
    async def model_recipe_inspect(request):
        """Explicit read-only resource card, usable from any ordinary canvas."""
        from .model_recipe_cards import inspect_installed_recipe

        if request.content_length is None or not 0 < request.content_length <= 8192:
            raise ValueError("Recipe inspection needs a bounded explicit request")
        body = await request.json()
        if type(body) is not dict or set(body) != {"category", "selection"}:
            raise ValueError("Select exactly one resource; no auto replacement or model path")
        return web.json_response(await asyncio.to_thread(
            inspect_installed_recipe, body["category"], body["selection"]))

    @routes.get(PREFIX + "/d3/routes")
    @guarded
    async def d3_routes(_request):
        """List D3 native hand-off routes without touching a project or queue."""
        import nodes

        return web.json_response(inspect_d3_routes(node_ids=nodes.NODE_CLASS_MAPPINGS.keys()))

    @routes.post(PREFIX + "/d3/preflight")
    @guarded
    async def d3_preflight(request):
        """Preflight one saved Director shot before handing it to a D3 route."""
        body = await request.json()
        return web.json_response(
            await asyncio.to_thread(
                inspect_d3_routes,
                body.get("project"),
                body.get("shot_id"),
                get_store(),
                capability=body.get("capability"),
            )
        )

    @routes.post(PREFIX + "/d3/handoff")
    @guarded
    async def d3_handoff(request):
        """Return an exact allow-listed native workflow/README without queuing."""
        body = await request.json()
        result = await asyncio.to_thread(
            handoff_d3_route,
            str(body.get("capability", "")),
            body.get("file"),
        )
        return web.json_response(result)

    @routes.post(PREFIX + "/d3/package")
    @guarded
    async def d3_package(request):
        """Export the current project plus an exact native route hand-off."""
        body = await request.json()
        result = await asyncio.to_thread(
            export_d3_package,
            str(body.get("capability", "")),
            body.get("project"),
            body.get("shot_id"),
            get_store(),
        )
        return web.json_response(result)

    _REGISTERED = True
    return True


def export_preflight_workflow(project, shot_id):
    """A real native CPU contract graph, not a mislabeled runnable GPU recipe."""
    from .director_project import canonical, validate_project

    project = validate_project(project)
    if shot_id not in {s["id"] for s in project["doc"]["shots"]}:
        raise ValueError("镜头身份不存在")
    values = [canonical(project), shot_id]
    api = {
        "1": {
            "class_type": "MiniMaxH3DirectorProjectT8",
            "inputs": {"project_json": values[0], "shot_id": shot_id},
            "_meta": {"title": "曜石导演台 · D1 CPU预检（不生成）"},
        }
    }
    workflow = {
        "id": str(uuid.uuid4()),
        "version": 0.4,
        "last_node_id": 1,
        "last_link_id": 0,
        "nodes": [
            {
                "id": 1,
                "type": "MiniMaxH3DirectorProjectT8",
                "pos": [160, 140],
                "size": [520, 260],
                "flags": {},
                "order": 0,
                "mode": 0,
                "inputs": [],
                "outputs": [
                    {"name": name, "type": kind, "links": None}
                    for name, kind in (
                        ("compiled_prompt", "STRING"),
                        ("width", "INT"),
                        ("height", "INT"),
                        ("length", "INT"),
                        ("media_map_json", "STRING"),
                        ("report_json", "STRING"),
                    )
                ],
                "properties": {
                    "Node name for S&R": "MiniMaxH3DirectorProjectT8",
                    "cnr_id": "minimax-h3-audio-t8",
                },
                "widgets_values": values,
            }
        ],
        "links": [],
        "groups": [],
        "config": {},
        "extra": {
            "t8_director": {
                "project_id": project["id"],
                "scope": "D1 CPU preflight only; not generation",
            }
        },
    }
    return {"workflow": workflow, "api_snapshot": api}
