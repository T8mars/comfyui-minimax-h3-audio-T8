"""Read-only, per-version reshoot advice. This never issues a stage cache hit."""
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

from .director_batch import model_selections
from .director_film import result_key, output_videos
from .director_project import contained, file_sha, sha
from .director_stage_reuse import is_low_preview


def _output_digest(root, record, seen):
    media, = output_videos(record)
    name = media["filename"]
    if (not name or "/" in name or "\\" in name or (media.get("type") or "output") != "output"):
        raise ValueError("不是唯一持久成片")
    path = contained(root, str(Path((media.get("subfolder") or "").replace("\\", "/")) / name))
    if path not in seen:
        seen[path] = file_sha(path)
    if record.get("media_sha256") not in (None, seen[path]):
        raise ValueError("外片内容已变化")
    return seen[path]


def _graph(prompt):
    result = deepcopy(prompt)
    for node in result.values():
        if node["class_type"] == "MiniMaxH3SafeAVSaveT8Advanced":
            # Retry-specific output directories are not inference inputs.
            node["inputs"].pop("filename_prefix", None)
    return result


def _facts(shot):
    return [(r["role"], r.get("native"), r["asset_id"], r.get("sha256"))
            for r in shot.get("media_map", ())]


def _changes(old, current, previous, shot):
    reasons = []
    if old.get("seed") != current["seed"]:
        reasons.append("种子变化")
    if _facts(previous) != _facts(shot):
        reasons.append("生效参考、首尾帧、声音或素材内容变化")
    if previous.get("audio_selection") != shot.get("audio_selection"):
        reasons.append("音轨或取段变化")
    before, after = _graph(old["prompt"]), _graph(current["prompt"])
    if list(model_selections(before)) != list(model_selections(after)):
        reasons.append("底模、适配器或加载顺序变化")
    if before != after and not reasons:
        reasons.append("编译图发生变化（文案、时长、强度或采样设置）")
    return reasons


def _propagate(rows, edges):
    # Only actual input edges count. Do not enqueue a consumer of an obsolete
    # frame before a new take is adopted and its input is explicitly rebound.
    for _ in range(len(rows)):
        changed = False
        for child, parents in edges.items():
            row = rows[child]
            for parent in parents:
                source = rows[parent]
                if source["state"] == "keep":
                    continue
                uncertain = source["state"] == "unknown"
                why = f"引用第 {source['position']} 镜，" + (
                    "来源尚不能确认" if uncertain else "请先采用上游新版并重新取帧或绑定参考")
                if why not in row["reasons"]:
                    row["reasons"].append(why)
                next_state = "unknown" if uncertain else "rebuild"
                if row["state"] == "unknown" or not row["can_compile"]:
                    next_state = "unknown"
                if row["state"] != next_state or row["ready"]:
                    row.update(state=next_state, ready=False)
                    changed = True
        if not changed:
            break


def plan(project, records, root, build, snapshot, resolve_model, verify_weights=False):
    owner = project["id"]
    by_shot = defaultdict(list)
    origins = defaultdict(set)
    files, versions, rows, active, edges = {}, {}, {}, {}, defaultdict(set)
    assets = {item["id"]: item for item in project["assets"]}
    for record in records:
        if record.get("project_id", owner) != owner or is_low_preview(record.get("recipe")) or record.get("preview_only"):
            continue
        by_shot[record["shot_id"]].append(record)
        if record.get("state") != "success" or record.get("integrity_error"):
            continue
        try:
            key = result_key(record)
            digest = _output_digest(root, record, files)
            if key:
                versions[(record["shot_id"], key)] = digest
                origins[digest].add(record["shot_id"])
        except (KeyError, TypeError, ValueError, OSError):
            continue
    weights = {}
    for index, raw in enumerate(project["doc"]["shots"], 1):
        sid = raw["id"]
        row = rows[sid] = {"shot_id": sid, "position": index, "state": "unknown",
            "ready": False, "reasons": [], "can_compile": False, "version": raw.get("adoptedResultId"),
            "weight_check": "not_verified", "input_count": 0}
        try:
            compiled = build(sid)
            shot = compiled["shot"]
            active[sid] = shot
            row.update(can_compile=True, input_count=len(shot.get("media_map", ())))
            matches = [r for r in by_shot[sid] if result_key(r) == row["version"]] if row["version"] else []
            if not row["version"]:
                if not by_shot[sid] or all(r["state"] in ("error","cancelled","missing") for r in by_shot[sid]):
                    row.update(state="missing", ready=True, reasons=["没有成功成片，可另存候选"])
                else:
                    row["reasons"].append("有候选或未结束的任务，尚未明确采用版本")
                continue
            if len(matches) != 1 or not versions.get((sid, row["version"])):
                row["reasons"].append("采用版本缺失、重复或文件不可核对，未替换为其它版本")
                continue
            match = matches[0]
            if not match.get("snapshot_available") or not match.get("request_id"):
                row["reasons"].append("外部成片或旧版本无完整快照")
                continue
            evidence = snapshot(match["request_id"])
            old = evidence["snapshot"]
            if (not evidence.get("complete") or evidence.get("project_id") != owner or
                    evidence.get("request_id") != match["request_id"] or old["shot_id"] != sid or
                    evidence.get("prompt_id") != match["prompt_id"] or old["project"]["id"] != owner):
                raise ValueError("成片与项目或请求身份不一致")
            previous, = [item for item in old["report"]["shots"] if item["id"] == sid]
            reasons = _changes(old, compiled, previous, shot)
            digests = old["report"].get("selected_weight_sha256")
            if verify_weights and not reasons:
                expected = set(model_selections(compiled["prompt"]))
                if not expected or not isinstance(digests, dict) or set(digests) != {f"{k}:{n}" for k,n in expected}:
                    row["reasons"].append("原版本没有完整模型摘要，不能确认权重一致")
                    continue
                for category, name in sorted(expected):
                    path = Path(resolve_model(category, name)).resolve()
                    if path not in weights:
                        weights[path] = file_sha(path)
                    if weights[path] != digests[f"{category}:{name}"]:
                        reasons.append(f"模型内容变化：{name}")
                row["weight_check"] = "different" if reasons else "matched"
            row.update(state="rebuild" if reasons else "keep", ready=bool(reasons),
                       reasons=reasons or ["已采用成片存在，编译输入一致"])
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            row["reasons"].append("编译或核对失败：" + str(exc))
    for sid, shot in active.items():
        row = rows[sid]
        for item in shot.get("media_map", ()):
            asset = assets.get(item["asset_id"], {})
            provenance = asset.get("source_frame") or {}
            digest = provenance.get("media_sha256") or item.get("sha256")
            parents = origins.get(digest, set()).intersection(rows) - {sid}
            if not parents and not provenance:
                continue
            if len(parents) != 1:
                row.update(state="unknown", ready=False)
                row["reasons"].append("取帧来源不唯一或未能匹配本项目，未按镜头顺序猜测")
                continue
            parent, = parents
            edges[sid].add(parent)
            selected = rows[parent]["version"]
            if selected and versions.get((parent, selected)) not in (None, digest):
                row["reasons"].append(f"仍引用第 {rows[parent]['position']} 镜的旧版，请先核对并重新绑定")
                row.update(state="rebuild" if row["state"] != "unknown" else "unknown", ready=False)
    _propagate(rows, edges)
    return {"schema": "t8.director.reshoot.v1", "project_id": owner,
            "rows": list(rows.values()), "stage_reuse_authorized": False,
            "plan_sha256": sha({"project": project, "rows": list(rows.values()),
                "versions": sorted((a,b,d) for (a,b),d in versions.items())})}
