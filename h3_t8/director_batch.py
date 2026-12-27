"""Durable, frozen, sequential Director batches; never submits work on read.

The request receipt is the authority for a submitted shot.  A batch only
coordinates immutable shot inputs and records output-media evidence; it never
interprets an old output filename as proof that a shot finished.
"""

from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path
import uuid

from .director_project import (
    atomic_json, contained, file_sha, identity, referenced_assets, sha, compile_project, exact_generation_seed,
)
from .director_outcomes import receipt_owner, require_unique_prompt, scan_request_receipts, terminal_payload


SCHEMA = "t8.minimax_h3.director_batch.v1"
SELECTION_SCHEMA = "t8.minimax_h3.director_batch.v2"
_MEDIA_CLOCK = "director_24fps_av_v1"


def _request_id(batch_id, index, shot_id, attempt):
    suffix = f"{index}:{shot_id}" if attempt == 0 else f"{index}:{shot_id}:retry:{attempt}"
    return str(uuid.uuid5(uuid.UUID(batch_id), suffix))


def _path(store, batch_id):
    return contained(store.root, f"batches/{identity(batch_id)}.json")


def _fingerprint(project, seed, built, resources, selection=None):
    value = {"project": project, "seed": seed, "built": built, "resources": resources}
    if selection is not None:
        value["selection"] = selection
    return sha(value)


def batch_selection(project, seed, shot_ids=None, seed_map=None):
    """Resolve a subset in project order, with an explicit immutable seed per UUID."""
    all_shots = project["doc"]["shots"]
    all_ids = [identity(shot["id"]) for shot in all_shots]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("批次镜头身份不能重复")
    if shot_ids is None:
        shot_ids = all_ids
    if (not isinstance(shot_ids, list) or not 1 <= len(shot_ids) <= 200
            or any(not isinstance(sid, str) for sid in shot_ids)
            or len(set(shot_ids)) != len(shot_ids) or not set(shot_ids) <= set(all_ids)):
        raise ValueError("请选择项目内 1–200 个不重复的镜头")
    shots = [shot for shot in all_shots if shot["id"] in shot_ids]
    seed = exact_generation_seed(seed)
    if seed_map is None:
        # Legacy clients retain their original base+position seeds, even for a subset.
        seed_map = {sid: seed + all_ids.index(sid) for sid in shot_ids}
    if (not isinstance(seed_map, dict) or set(seed_map) != set(shot_ids)
            or any(type(value) is not int or not 0 <= value < 2**64 for value in seed_map.values())):
        raise ValueError("批次需要每个选中镜头的有效种子，不能缺失或包含其它镜头")
    return shots, {shot["id"]: seed_map[shot["id"]] for shot in shots}


def selected_project(project, shots):
    """A validation/resource view only; the durable batch keeps the full project."""
    selected = {**project, "doc": {**project["doc"], "shots": shots}, "current": shots[0]["id"]}
    referenced = referenced_assets(selected, evidence_context=project)
    selected["assets"] = [asset for asset in project.get("assets", []) if asset.get("id") in referenced]
    return selected


def compile_batch_selection(project, store, shot_ids):
    shots, _ = batch_selection(project, 0, shot_ids)
    report = compile_project(selected_project(project, shots), store, candidate_context=project)
    positions = {shot["id"]: index for index, shot in enumerate(project["doc"]["shots"], 1)}
    for error in report["errors"]:
        if error.get("shot_id") in positions:
            error["shot_number"] = positions[error["shot_id"]]
    report["selection"] = {"shot_ids": [shot["id"] for shot in shots]}
    report.pop("compilation_sha256", None)
    report["compilation_sha256"] = sha(report)
    return report


_MODEL_INPUTS = {
    "UNETLoader": ("unet_name", "diffusion_models"),
    "VAELoader": ("vae_name", "vae"),
    "CLIPLoader": ("clip_name", "clip"),
    "MiniMaxH3LoRACompatibilityLoaderT8Advanced": ("lora_name", "loras"),
    "MiniMaxH3LearnedLatentUpscaleT8Advanced": ("model_name", "latent_upscale_models"),
    "MiniMaxH3SemanticBridgeConfigT8": ("model_name", "semantic_bridge"),
    "MiniMaxH3HyperFlowLoaderT8Advanced": ("hyperflow_file", "hyperflow_selection"),
    "MiniMaxH3HyperFlowFreshLoaderEXPT8": ("hyperflow_file", "hyperflow_selection"),
    "MiniMaxH3FunControlLoaderT8Advanced": ("control_net_name", "fun_control_selection"),
}


def model_selections(prompt):
    """Yield all actually requested files, including rows in a shared hook loader."""
    for node in prompt.values():
        kind = node.get("class_type")
        if kind == "MiniMaxH3AttachLoRAWindowsT8":
            from .lora_windows import _active_rows
            for row in _active_rows(json.loads(node["inputs"]["windows_json"])):
                yield "loras", row["name"]
        elif kind in _MODEL_INPUTS:
            field, folder = _MODEL_INPUTS[kind]
            name = node["inputs"][field]
            if folder == "loras" and name == "disabled":
                continue
            yield folder, name


def record_model_digests(plan, resources):
    # Do not include local model paths in portable snapshots. Only list files
    # in this shot, not every model used by other shots of the same batch.
    models = resources["models"]
    relevant = {f"{folder}:{name}" for folder, name in model_selections(plan["prompt"])}
    if relevant and relevant.issubset(models) and isinstance(plan.get("report"), dict):
        plan["report"]["selected_weight_sha256"] = {
            key: models[key]["sha256"] for key in sorted(relevant)}


def capture_resources(store, project, built, resolve_model, *, evidence_context=None):
    """Hash actual selected weight files and referenced assets once per batch.

    resolve_model(folder,name) must use the same configured Core search roots as
    the node, not an invented models_dir or a filename heuristic.
    """
    models = {}
    for plan in built:
        for folder, name in model_selections(plan["prompt"]):
            key = f"{folder}:{name}"
            if key in models:
                continue
            path = Path(resolve_model(folder, name)).resolve()
            if not path.is_file():
                raise ValueError(f"冻结批次缺少所选模型：{folder}/{name}")
            models[key] = {"folder": folder, "name": name, "path": str(path),
                           "size": path.stat().st_size, "sha256": file_sha(path)}
    assets = {}
    active_assets = referenced_assets(project, evidence_context=evidence_context, include_controls=False)
    for plan in built:
        active_assets.update(row["asset_id"] for row in plan.get("shot", {}).get("control_regions", ()))
    for aid in sorted(active_assets):
        item = store.asset(aid, verify=True)
        assets[aid] = {"sha256": item["sha256"], "server_path": item["server_path"]}
    return {"models": models, "assets": assets}


def verify_resources(store, resources, resolve_model):
    """Fail closed if selected bytes or resolution changed after batch start."""
    for item in resources["models"].values():
        path = Path(resolve_model(item["folder"], item["name"])).resolve()
        if (str(path) != item["path"] or not path.is_file() or
                path.stat().st_size != item["size"] or file_sha(path) != item["sha256"]):
            raise ValueError(f"冻结批次模型已变化：{item['folder']}/{item['name']}；不会提交下一镜")
    for aid, frozen in resources["assets"].items():
        item = store.asset(aid, verify=True)
        if (item["sha256"] != frozen["sha256"] or item["server_path"] != frozen["server_path"]):
            raise ValueError(f"冻结批次素材已变化：{aid}；不会提交下一镜")


def create_batch(store, batch_id, project, seed, built, resources, *, shot_ids=None, seed_map=None):
    """Persist a validated project's exact inputs before any GPU submission."""
    batch_id = identity(batch_id)
    identity(project["id"])
    explicit_selection = shot_ids is not None or seed_map is not None
    shots, seeds = batch_selection(project, seed, shot_ids, seed_map)
    if not isinstance(shots, list) or not shots or len(shots) > 200:
        raise ValueError("批次镜头数量必须为 1–200")
    if len({identity(shot["id"]) for shot in shots}) != len(shots):
        raise ValueError("批次镜头身份不能重复")
    if len(built) != len(shots) or not all(isinstance(plan.get("prompt"), dict) for plan in built):
        raise ValueError("每个冻结镜头都需要正式 Core 生成图")
    if explicit_selection and any(plan.get("seed") != seeds[shot["id"]] for shot, plan in zip(shots, built)):
        raise ValueError("编译图种子与镜头种子映射不一致")
    seed = exact_generation_seed(seed)
    # batch_selection checks each effective uint64, including the final
    # sequential seed. An explicit map need not consume any base-seed offset.
    selection = {"shot_ids": [shot["id"] for shot in shots], "seed_map": seeds} if explicit_selection else None
    # Never accept a mutable client-supplied item list, receipt or job state.
    batch = {
        "schema": SELECTION_SCHEMA if explicit_selection else SCHEMA,
        "id": batch_id,
        "project_id": project["id"],
        "fingerprint": _fingerprint(project, seed, built, resources, selection),
        "project": project,
        "resources": resources,
        "items": [
            {
                "shot_id": shot["id"],
                "seed": seeds[shot["id"]],
                "request_id": _request_id(batch_id, index, shot["id"], 0),
                "attempt": 0,
                "previous_request_ids": [],
                "built": built[index],
            }
            for index, shot in enumerate(shots)
        ],
    }
    if explicit_selection:
        batch.update(selection=selection, base_seed=seed)
    path = _path(store, batch_id)
    if path.exists():
        existing = load_batch(store, batch_id)
        if existing != batch:
            raise ValueError("批次身份已用于不同的项目或生成配置")
        return existing
    atomic_json(path, batch)
    return batch


def load_batch(store, batch_id):
    batch = json.loads(_path(store, batch_id).read_text(encoding="utf-8"))
    if (not isinstance(batch, dict) or batch.get("schema") not in (SCHEMA, SELECTION_SCHEMA)
            or batch.get("id") != identity(batch_id)):
        raise ValueError("批次身份或格式已损坏")
    project = batch.get("project")
    if not isinstance(project, dict) or project.get("id") != batch.get("project_id"):
        raise ValueError("批次项目身份已损坏")
    items = batch.get("items")
    doc = project.get("doc")
    shots = doc.get("shots") if isinstance(doc, dict) else None
    if not isinstance(shots, list) or not all(isinstance(s, dict) and "id" in s for s in shots):
        raise ValueError("批次镜头列表已损坏")
    if batch["schema"] == SCHEMA and ("base_seed" in batch or "selection" in batch):
        raise ValueError("旧批次不能带独立种子或选择快照")
    selection = None
    if batch["schema"] == SELECTION_SCHEMA:
        selection = batch.get("selection")
        if not isinstance(selection, dict) or type(batch.get("base_seed")) is not int:
            raise ValueError("批次选择快照已损坏")
        shots, seeds = batch_selection(project, batch["base_seed"], selection.get("shot_ids"), selection.get("seed_map"))
        if selection != {"shot_ids": [shot["id"] for shot in shots], "seed_map": seeds}:
            raise ValueError("批次选择顺序已损坏")
    if not isinstance(items, list) or not items or len(items) != len(shots):
        raise ValueError("批次镜头列表已损坏")
    for index, (shot, item) in enumerate(zip(shots, items)):
        if not isinstance(item, dict) or shot.get("id") != identity(item.get("shot_id")):
            raise ValueError("批次镜头顺序已损坏")
        attempt = item.get("attempt")
        if type(attempt) is not int or not 0 <= attempt <= 50:
            raise ValueError("批次尝试次数已损坏")
        previous = [_request_id(batch["id"], index, shot["id"], number) for number in range(attempt)]
        if item.get("previous_request_ids") != previous:
            raise ValueError("批次旧尝试身份已损坏")
        expected_request_id = _request_id(batch["id"], index, shot["id"], attempt)
        if item.get("request_id") != expected_request_id:
            raise ValueError("批次请求身份已损坏")
        if type(item.get("seed")) is not int or item["seed"] < 0 or item["seed"] >= 2**64:
            raise ValueError("批次种子已损坏")
    if batch.get("fingerprint") != _fingerprint(
        project, batch.get("base_seed", items[0]["seed"]), [item.get("built") for item in items], batch.get("resources"), selection,
    ):
        raise ValueError("批次快照身份已损坏")
    expected_seeds = [selection["seed_map"][item["shot_id"]] for item in items] if selection else list(range(items[0]["seed"], items[0]["seed"] + len(items)))
    if [item["seed"] for item in items] != expected_seeds:
        raise ValueError("批次种子顺序已损坏")
    return batch


def retry_batch_item(store, batch_id, index):
    """Explicitly abandon one terminal/verified-stale attempt, not past successes."""
    batch = load_batch(store, batch_id)
    item = batch["items"][index]
    if item["attempt"] >= 50:
        raise ValueError("此镜头已经达到安全重试上限")
    item["previous_request_ids"].append(item["request_id"])
    item["attempt"] += 1
    item["request_id"] = _request_id(batch_id, index, item["shot_id"], item["attempt"])
    atomic_json(_path(store, batch_id), batch)
    return load_batch(store, batch_id)


def _video_paths(outputs, output_root):
    """Resolve only Core output MP4 metadata under the configured output root."""
    result = []
    for value in outputs.values():
        if not isinstance(value, dict):
            continue
        for key in ("videos", "gifs", "video", "images"):
            for item in value.get(key) or []:
                if not isinstance(item, dict):
                    continue
                filename = item.get("filename")
                if not isinstance(filename, str) or not filename.lower().endswith((".mp4", ".mov", ".mkv", ".webm")):
                    continue
                if item.get("type", "output") != "output":
                    continue
                folder = item.get("subfolder") or ""
                if not isinstance(folder, str):
                    continue
                path = contained(output_root, str(Path(folder.replace("\\", "/")) / filename))
                result.append(path)
    return result


def _delivery_contract(item):
    """Use the frozen compiler shot, never the mutable current project."""
    try:
        shot = item["built"]["shot"]
        expected = {
            "frames": shot["time"]["delivery_trim_frames"],
            "width": shot["canvas"]["width"],
            "height": shot["canvas"]["height"],
            "seconds": shot["time"]["requested_seconds"],
        }
    except (KeyError, TypeError) as error:
        raise ValueError("冻结镜头缺少音画交付规格") from error
    if (any(type(expected[key]) is not int or expected[key] <= 0 for key in ("frames", "width", "height"))
            or type(expected["seconds"]) not in (int, float)
            or not math.isfinite(expected["seconds"]) or expected["seconds"] <= 0):
        raise ValueError("冻结镜头音画交付规格已损坏")
    return expected


def _check_delivery(evidence, expected):
    if any(evidence[key] != expected[key] for key in ("frames", "width", "height")):
        raise ValueError("成片帧数或画幅与冻结镜头不一致")
    samples = evidence.get("audio_samples")
    rate = evidence.get("audio_sample_rate")
    if (type(samples) is not int or samples <= 0 or type(rate) is not int or rate <= 0):
        raise ValueError("成片音频长度与冻结镜头不一致")
    # Allow at most two AAC-sized priming/padding frames, not an arbitrary
    # fraction of a short scene. The small capped relative term covers longer
    # non-AAC Core outputs without accepting materially truncated audio.
    tolerance = max(2048 / rate, min(0.05, 0.02 * expected["seconds"]))
    if abs(samples / rate - expected["seconds"]) > tolerance:
        raise ValueError("成片音频长度与冻结镜头不一致")


def _media_evidence(paths, output_root, expected):
    """Decode complete Director video and mandatory AV audio once."""
    from .director_media import batch_media

    evidence = []
    for path in paths:
        try:
            decoded = batch_media(path)
        except Exception as error:
            raise ValueError(f"输出视频无法完整解码：{path.name}: {error}") from error
        item = {"file": str(path.relative_to(Path(output_root).resolve())),
                "sha256": file_sha(path), "audio_stream": True, "clock": _MEDIA_CLOCK, **decoded}
        _check_delivery(item, expected)
        evidence.append(item)
    return evidence


_LEGACY_FIELDS = {"file", "sha256", "frames", "width", "height", "audio_stream", "audio_frames"}
_TIMED_FIELDS = _LEGACY_FIELDS | {"audio_samples", "audio_sample_rate"}
_CLOCK_FIELDS = _TIMED_FIELDS | {"clock"}


def _upgrades_media(frozen, media):
    # Preserve *every* previous value, including file identity and JSON types.
    # Both pre-duration and pre-PTS receipts need one full decode to upgrade.
    if not isinstance(frozen, list) or len(frozen) != len(media):
        return False
    for old, new in zip(frozen, media):
        if not isinstance(old, dict) or set(old) not in (
                _LEGACY_FIELDS, _LEGACY_FIELDS | {"clock"}, _TIMED_FIELDS, _CLOCK_FIELDS):
            return False
        if sha(old) != sha({k: new[k] for k in old}):
            return False
    return True


def _refresh_cached_media(evidence, paths, output_root, expected):
    """Check the persisted decoder receipt without decoding every video on poll.

    The receipt digest catches accidental damage to evidence fields. File hashes
    are still rechecked because the output itself may have changed on disk.
    """
    if not isinstance(evidence, list) or len(evidence) != len(paths):
        raise ValueError("已核对视频数量或形状已损坏")
    refreshed = []
    root = Path(output_root).resolve()
    for item, path in zip(evidence, paths):
        if not isinstance(item, dict) or set(item) != _CLOCK_FIELDS or item["clock"] != _MEDIA_CLOCK:
            raise ValueError("已核对视频字段已损坏")
        if item["file"] != str(path.relative_to(root)):
            raise ValueError("已核对视频路径与输出不一致")
        for field in ("frames", "width", "height", "audio_frames"):
            if type(item[field]) is not int or item[field] <= 0:
                raise ValueError("已核对视频尺寸或帧数已损坏")
        if item["audio_stream"] is not True:
            raise ValueError("已核对视频缺少音频轨道")
        if not isinstance(item["sha256"], str) or len(item["sha256"]) != 64:
            raise ValueError("已核对视频哈希已损坏")
        _check_delivery(item, expected)
        refreshed.append({**item, "sha256": file_sha(path)})
    return refreshed


def batch_cursor(batch, index):
    if index is None:
        return None
    item = (batch.get("items") or [])[index]
    return {"index": index, "shot_id": item["shot_id"], "request_id": item["request_id"],
            "attempt": item["attempt"], "project_id": batch["project_id"], "batch_id": batch["id"]}


def cursor_is_current(expected, current):
    """Strict JSON boundary: booleans are not equal to numeric attempt IDs."""
    return (type(expected) is dict and type(current) is dict
            and set(expected) == set(current)
            and all(type(expected[k]) is type(value) and expected[k] == value
                    for k, value in current.items()))


def attempt_generation(item, project_id):
    """Keep every new batch result outside the legacy prefix-only recovery scan.

    The frozen graph is unchanged; the actual queued graph and its receipt
    stamp the same request-specific destination, including across later retries.
    """
    built = deepcopy(item["built"])
    base = f"T8_Director/{identity(project_id)[:8]}"
    shot = identity(item["shot_id"])[:8]
    request = identity(item["request_id"])
    for node in built["prompt"].values():
        if node.get("class_type") == "MiniMaxH3SafeAVSaveT8Advanced":
            inputs = node["inputs"]
            if inputs.get("filename_prefix") == f"{base}/{shot}":
                inputs["filename_prefix"] = f"{base}/attempts/{request}/{shot}"
    return built


def validate_attempt_outputs(receipt, project_id, shot_id, request_id, outputs, output_root):
    base = f"T8_Director/{project_id[:8]}/attempts/{request_id}"
    shot = shot_id[:8]
    graph = (receipt.get("snapshot") or {}).get("prompt") or {}
    owns_destination = any(node.get("class_type") == "MiniMaxH3SafeAVSaveT8Advanced"
                           and node.get("inputs", {}).get("filename_prefix") == f"{base}/{shot}"
                           for node in graph.values())
    if owns_destination:
        directory = contained(output_root, base)
        paths = _video_paths(outputs, output_root)
        if not paths or any(path.parent != directory or not path.stem.startswith(f"{shot}_") for path in paths):
            raise ValueError("输出不属于当前生成尝试")
    return owns_destination


def _pending_delivery(receipt, item, prompt_id):
    saved = receipt.get("pending_delivery")
    if saved is None:
        return None
    if not isinstance(saved, dict) or set(saved) != {"attempt", "observed", "digest"}:
        raise ValueError("待交付回执形状已损坏")
    body = {"attempt": [item["request_id"], prompt_id, receipt.get("snapshot_sha256")],
            "observed": terminal_payload(saved["observed"])}
    if (body["observed"] is None or body["observed"]["state"] != "success"
            or body["attempt"] != saved["attempt"] or sha(body) != saved["digest"]):
        raise ValueError("待交付的保存回执与此镜头尝试不符")
    return body["observed"]


def _remember_delivery(receipt, item, prompt_id, observed):
    body = {"attempt": [item["request_id"], prompt_id, receipt.get("snapshot_sha256")],
            "observed": terminal_payload(observed)}
    receipt["pending_delivery"] = {**body, "digest": sha(body)}


def _previous_attempts(store, project_id, item, receipts, prompts, expected):
    """Historical receipts remain read-only and never determine the batch cursor."""
    history = []
    for attempt, rid in enumerate(item["previous_request_ids"]):
        entry = {"attempt": attempt, "request_id": rid, "shot_id": item["shot_id"],
                 "prompt_id": None, "state": "unknown", "superseded": True}
        try:
            receipt = receipts.get(contained(store.root, f"requests/{rid}.json"))
            if not isinstance(receipt, dict):
                history.append(entry)
                continue
            prompt_id = identity(receipt["prompt_id"])
            require_unique_prompt(prompts, prompt_id)
            if (receipt.get("fingerprint") != expected
                    or receipt_owner(receipt) != (project_id, item["shot_id"])):
                raise ValueError("上一尝试的回执不属于同一冻结镜头")
            entry["prompt_id"] = prompt_id
            saved = receipt.get("terminal")
            if isinstance(saved, dict) and "prompt_id" in saved and saved["prompt_id"] != prompt_id:
                raise ValueError("上一尝试的终态身份与回执不符")
            terminal = terminal_payload(saved)
            if terminal is not None:
                entry["state"] = terminal["state"]
            elif saved is not None:
                entry["state"] = "needs_review"
        except (ValueError, KeyError, TypeError):
            entry["state"] = "needs_review"
        history.append(entry)
    return history


def _after_restart(receipt, core_epoch):
    original = receipt.get("core_epoch")
    return (isinstance(original, str) and bool(original.strip())
            and isinstance(core_epoch, str) and bool(core_epoch.strip()) and original != core_epoch)


def batch_status(store, batch_id, status_lookup, output_root, *, core_epoch=None):
    """Reconcile receipts against Core and media, with no queue side effect."""
    batch = load_batch(store, batch_id)
    request_ids = (rid for item in batch["items"]
                   for rid in (item["request_id"], *item["previous_request_ids"]))
    receipts, prompts = scan_request_receipts(store, request_ids=request_ids)
    records = []
    for item in batch["items"]:
        receipt_path = contained(store.root, f"requests/{item['request_id']}.json")
        row = {key: value for key, value in item.items() if key != "built"}
        row.update(state="not_submitted", prompt_id=None, retry_available=False)
        expected = sha({"project": {**batch["project"], "current": item["shot_id"]},
                        "seed": item["seed"], "shot_id": item["shot_id"]})
        row["previous_attempts"] = _previous_attempts(
            store, batch["project_id"], item, receipts, prompts, expected)
        pending_write, verified_attempt, owns_completed_delivery = None, False, False
        if receipt_path in receipts:
            receipt = {}
            try:
                receipt = receipts[receipt_path]
                if not isinstance(receipt, dict):
                    raise ValueError("生成回执顶层形状已损坏")
                prompt_id = identity(receipt["prompt_id"])
                row["prompt_id"] = prompt_id
                require_unique_prompt(prompts, prompt_id)
                if receipt.get("fingerprint") != expected:
                    raise ValueError("生成回执与冻结批次不一致")
                if receipt_owner(receipt) != (batch["project_id"], item["shot_id"]):
                    raise ValueError("生成回执归属与冻结批次不一致")
                if receipt.get("state") not in {"queued", "submitting"}:
                    raise ValueError("生成回执状态已损坏")
                verified_attempt = True
                terminal = receipt.get("terminal")
                # A sealed pending delivery is not a successful media result.
                # Its exact request/prompt/graph can however survive a restart
                # and prove which path to recheck without re-running inference.
                owns_completed_delivery = "pending_delivery" in receipt
                pending = _pending_delivery(receipt, item, prompt_id)
                if terminal is not None:
                    observed = terminal
                elif pending is not None:
                    live = status_lookup(prompt_id)
                    if (not isinstance(live, dict) or
                            ("prompt_id" in live and live["prompt_id"] != prompt_id)
                            or live.get("state") not in {"success", "unknown"}
                            or (live["state"] == "success" and live.get("outputs", {}) != pending["outputs"])):
                        raise ValueError("当前任务记录与已保存的待交付身份冲突")
                    observed = pending
                else:
                    observed = status_lookup(prompt_id)
                if (not isinstance(observed, dict)
                        or ("prompt_id" in observed and observed["prompt_id"] != prompt_id)):
                    raise ValueError("生成回执终态形状或任务身份已损坏")
                state = observed.get("state")
                terminal_states = {"success", "error", "cancelled"}
                if not isinstance(state, str) or state not in terminal_states | {"queued", "running", "unknown"}:
                    raise ValueError("Core 未返回可确认的任务状态")
                if terminal is not None and state not in terminal_states:
                    raise ValueError("已保存的生成终态已损坏")
                outputs = observed.get("outputs", {})
                if not isinstance(outputs, dict):
                    raise ValueError("生成输出形状已损坏")
                if state == "success":
                    expected_delivery = _delivery_contract(item)
                    paths = _video_paths(outputs, output_root)
                    owned = validate_attempt_outputs(receipt, batch["project_id"], item["shot_id"],
                                                     item["request_id"], outputs, output_root)
                    if pending is not None and not owned:
                        raise ValueError("待交付不能通过旧的非独占目录恢复")
                    if owned:
                        owns_completed_delivery = True
                        if terminal is None:
                            row["delivery_pending"] = True
                            if pending is None:
                                _remember_delivery(receipt, item, prompt_id, observed)
                                pending_write = receipt
                    if not paths or not all(path.is_file() and path.stat().st_size > 0 for path in paths):
                        row["state"] = "needs_review"
                    else:
                        frozen = receipt.get("media_evidence")
                        digest = receipt.get("media_evidence_digest")
                        if digest is not None and (frozen is None or digest != sha(frozen)):
                            raise ValueError("已核对视频回执摘要已损坏")
                        # Older decodes counted frames and samples without checking
                        # their timestamps. Recheck once, retaining the file proof.
                        checked = (digest is not None and isinstance(frozen, list)
                                   and all(isinstance(item, dict) and set(item) == _CLOCK_FIELDS for item in frozen))
                        if checked:
                            media = _refresh_cached_media(frozen, paths, output_root, expected_delivery)
                        else:
                            media = _media_evidence(paths, output_root, expected_delivery)
                        if frozen is not None and not _upgrades_media(frozen, media):
                            row["state"] = "needs_review"
                        else:
                            row["state"] = "success"
                            row["media"] = media
                            row.pop("delivery_pending", None)
                            if terminal is None or not checked:
                                if terminal is None:
                                    receipt["terminal"] = terminal_payload(observed)
                                receipt["media_evidence"] = media
                                receipt["media_evidence_digest"] = sha(media)
                                receipt.pop("pending_delivery", None)
                                pending_write = receipt
                elif state in {"queued", "running", "error", "cancelled"}:
                    row["state"] = state
                    if state in {"error", "cancelled"} and terminal is None:
                        receipt["terminal"] = terminal_payload(observed)
                        pending_write = receipt
                else:
                    # Queue/history can disappear after a Core restart; do not
                    # turn an ambiguous submission into a new request.
                    row["state"] = "unknown"
                    row["retry_available"] = _after_restart(receipt, core_epoch)
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
                row["state"] = "needs_review"
            if row["state"] in {"error", "cancelled"}:
                row["retry_available"] = True
            elif row["state"] == "needs_review" and verified_attempt and not owns_completed_delivery:
                # A damaged receipt must not permit an in-flight job to be
                # queued again merely because the parser could not read it.
                try:
                    old_id = identity(receipt["prompt_id"])
                    current = status_lookup(old_id)
                    if (not isinstance(current, dict) or current.get("prompt_id", old_id) != old_id
                            or not isinstance(current.get("outputs", {}), dict)):
                        raise ValueError("Core 未返回当前尝试的有效状态")
                    row["retry_available"] = (
                        terminal_payload(current) is not None
                        or (current.get("state") == "unknown" and _after_restart(receipt, core_epoch))
                    )
                except (ValueError, KeyError, TypeError, OSError):
                    row["retry_available"] = False
        if pending_write is not None:
            # IO failure is not a parser error or permission to retry a job.
            atomic_json(receipt_path, pending_write)
        records.append(row)
    next_index = next((i for i, row in enumerate(records) if row["state"] != "success"), None)
    return {
        "schema": batch["schema"],
        "id": batch["id"],
        "project_id": batch["project_id"],
        "fingerprint": batch["fingerprint"],
        "items": records,
        "next_index": next_index,
        "next_cursor": batch_cursor(batch, next_index),
        "attempt_protocol": 1,
        "complete": next_index is None,
    }
