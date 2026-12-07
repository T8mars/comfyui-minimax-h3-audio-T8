"""Freeze two adopted editorial cut endpoints for an independent FL2VA shot."""

from copy import deepcopy
import re

from .director_film import film_media, load_film, prepare_film
from .director_frame import extract_frame
from .director_project import identity, sha, validate_project


FIELD = "transitionBinding"
SCHEMA = "t8.director.transition.v1"
_SOURCE_KEYS = {
    "shot_id", "version_id", "media_sha256", "frame", "in_frame", "out_frame",
    "frames", "asset_id", "asset_sha256",
}


def _sha256(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def validate_binding(binding):
    if (not isinstance(binding, dict) or set(binding) != {"schema", "film_id", "film_sha256", "sources", "sha256"}
            or binding.get("schema") != SCHEMA or not _sha256(binding.get("film_sha256"))
            or not _sha256(binding.get("sha256"))):
        raise ValueError("过渡镜来源记录无效")
    identity(binding["film_id"])
    rows = binding["sources"]
    if not isinstance(rows, list) or len(rows) != 2:
        raise ValueError("过渡镜必须同时记录左镜与右镜来源")
    for side, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) != _SOURCE_KEYS:
            raise ValueError("过渡镜来源字段不完整")
        identity(row["shot_id"])
        identity(row["asset_id"])
        if (not isinstance(row["version_id"], str) or not row["version_id"]
                or not _sha256(row["media_sha256"]) or not _sha256(row["asset_sha256"])):
            raise ValueError("过渡镜采用版本、媒体或取帧校验值无效")
        start, stop, count, frame = (row[k] for k in ("in_frame", "out_frame", "frames", "frame"))
        if (not all(type(k) is int for k in (start, stop, count, frame)) or not 0 <= start < stop <= count
                or frame != (start if side else stop - 1)):
            raise ValueError("过渡镜帧必须等于左镜采用末帧／右镜采用首帧")
    if rows[0]["shot_id"] == rows[1]["shot_id"] or sha({k: v for k, v in binding.items() if k != "sha256"}) != binding["sha256"]:
        raise ValueError("过渡镜来源记录校验不一致")


def transition_pair(project, active_id):
    """Pick neighbours in the current draft, or both sides of a linked transition."""
    rows = project["doc"]["shots"]
    active_id = identity(active_id)
    index = next((i for i, row in enumerate(rows) if row["id"] == active_id), -1)
    if index < 0:
        raise ValueError("过渡镜所在位置已变化，请重新选择")
    refreshing = FIELD in rows[index]
    if index + 1 >= len(rows) or (refreshing and index == 0):
        raise ValueError("过渡镜需要相邻的左右两镜")
    left, right = rows[index - 1 if refreshing else index], rows[index + 1]
    if not left.get("adoptedResultId") or not right.get("adoptedResultId"):
        raise ValueError("请先为左右两镜分别采用一条成功的成片")
    for row in (left, right):
        trim = row.get("filmTrim")
        if trim is not None and (not isinstance(trim, dict)
                                 or any(key in trim and type(trim[key]) is not int for key in ("in_frame", "out_frame"))):
            raise ValueError("左右镜采用范围必须是整数帧")
    return left, right


def _source(entry, frame, asset):
    return dict(shot_id=entry["shot_id"], version_id=entry["version_id"],
                media_sha256=entry["media_sha256"], frame=frame,
                in_frame=entry["in_frame"], out_frame=entry["out_frame"], frames=entry["media"]["frames"],
                asset_id=asset["id"], asset_sha256=asset["sha256"])


def prepare_transition(store, project, active_id, records, output_root):
    project = validate_project(project)
    left, right = transition_pair(project, active_id)
    # Reuse the same adoption, [in,out) and byte-freeze rules as film/EDL.
    # Other unfinished shots must not prevent a transition between this pair.
    subset = deepcopy(project)
    subset["current"] = left["id"]
    subset["doc"]["shots"] = [left, right]
    film = prepare_film(store, subset, records, output_root)
    if not film["ready"]:
        raise ValueError("；".join(f"{e['name']}：{e['message']}" for e in film["errors"]))
    assets, sources = [], []
    for index, entry in enumerate(film["entries"]):
        number = entry["in_frame"] if index else entry["out_frame"] - 1
        asset = extract_frame(store, project["id"], film["id"], index, number)["asset"]
        assets.append(asset)
        sources.append(_source(entry, number, asset))
    binding = dict(schema=SCHEMA, film_id=film["id"], film_sha256=film["sha256"], sources=sources)
    binding["sha256"] = sha(binding)
    validate_binding(binding)
    return {"binding": binding, "assets": assets, "names": [left["name"], right["name"]]}


def _current_sources(project, shot):
    binding = shot[FIELD]
    left, right = transition_pair(project, shot["id"])
    for current, frozen in zip((left, right), binding["sources"], strict=True):
        if current["id"] != frozen["shot_id"]:
            raise ValueError("左右镜头或排序已变化")
        if current["adoptedResultId"] != frozen["version_id"]:
            raise ValueError("左右镜采用版本已变化")
        trim = current.get("filmTrim")
        effective = [0, frozen["frames"]] if trim is None else [trim.get("in_frame", 0), trim.get("out_frame", frozen["frames"])]
        if effective != [frozen["in_frame"], frozen["out_frame"]]:
            raise ValueError("左右镜采用范围已变化")
    if shot["mode"] != "ends" or [shot.get("first"), shot.get("last")] != [x["asset_id"] for x in binding["sources"]]:
        raise ValueError("首尾帧或画面模式已手动更改")


def verify_transition(project, shot, assets, store):
    """Reject stale or substituted endpoints before any new prompt is prepared."""
    binding = shot[FIELD]
    validate_binding(binding)
    _current_sources(project, shot)
    if store is None:
        return None  # Draft-only compile paths cannot claim verified media.
    film = load_film(store, project["id"], binding["film_id"])
    if film["sha256"] != binding["film_sha256"] or len(film["entries"]) != 2:
        raise ValueError("原冻结剪辑清单已变化")
    for i, frozen in enumerate(binding["sources"]):
        entry = film["entries"][i]
        actual = assets.get(frozen["asset_id"])
        frame = entry["in_frame"] if i else entry["out_frame"] - 1
        expected_source = dict(media_sha256=entry["media_sha256"], frame=frame, fps=entry["media"]["fps"])
        if (not actual or actual.get("source_frame") != expected_source
                or _source(entry, frame, actual) != frozen):
            raise ValueError("首尾帧与冻结采纳版本的字节或帧号不一致")
        film_media(store, project["id"], binding["film_id"], i)
    return deepcopy(binding)
