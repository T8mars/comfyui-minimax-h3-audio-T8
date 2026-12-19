"""Director reference boards: immutable original identities, editable groupings."""
from copy import deepcopy
from io import BytesIO
from math import gcd
import re

FIELD = "referenceBoards"
LINKS = "referenceBoardCells"
PURPOSES = {
    "character": "仅参考该角色的外观，不沿用背景或姿态",
    "location": "仅参考地点、布景与空间，不参考其中的人物身份或外观",
    "pose": "仅参考姿势、姿态与动作，不参考人物身份或背景",
}
_SHA = re.compile(r"[a-f0-9]{64}")
_TAG_ESCAPE = str.maketrans("<>@", "＜＞＠")


def _shape(obj, keys):
    if not isinstance(obj, dict) or obj.keys() != set(keys.split()):
        raise ValueError("参考板记录字段无效")


def _label(value, *, empty=False):
    if not isinstance(value, str) or len(value) > 120 or (not empty and not value.strip()):
        raise ValueError("参考板名称或标签无效（最多120字）")


def validate(project, identity):
    doc = project["doc"]
    boards = doc.get(FIELD, [])
    if not isinstance(boards, list):
        raise ValueError("参考板必须是列表")
    board_ids, index = set(), {}
    for board in boards:
        _shape(board, "id title purpose cells")
        bid = identity(board["id"])
        if bid in board_ids or not isinstance(board["purpose"], str) or board["purpose"] not in PURPOSES:
            raise ValueError("参考板身份重复或用途无效")
        board_ids.add(bid)
        _label(board["title"])
        if not isinstance(board["cells"], list):
            raise ValueError("参考板格子必须是列表")
        for cell in board["cells"]:
            _shape(cell, "id asset_id sha256 width height label")
            cid = identity(cell["id"])
            identity(cell["asset_id"])
            if (cid in index or not isinstance(cell["sha256"], str) or not _SHA.fullmatch(cell["sha256"])
                    or any(type(cell[k]) is not int or cell[k] <= 0 for k in ("width", "height"))):
                raise ValueError("参考板格子身份、SHA 或原图尺寸无效")
            _label(cell["label"], empty=True)
            index[cid] = board["purpose"], cell
    for shot in doc["shots"]:
        links = shot.get(LINKS, {})
        if not isinstance(links, dict):
            raise ValueError("镜头参考板用途必须是对象")
        used = set()
        for purpose, cid in links.items():
            identity(cid)
            entry = index.get(cid)
            if entry is None or entry[0] != purpose:
                raise ValueError("镜头参考板格子不存在或用途不一致")
            if entry[1]["asset_id"] in used:
                raise ValueError("同一镜头不能把同一张原图用于多个参考板用途")
            used.add(entry[1]["asset_id"])


def cell_ids(project):
    return {cell["asset_id"] for board in project["doc"].get(FIELD, []) for cell in board["cells"]}


def remap(project, asset_map):
    for board in project["doc"].get(FIELD, []):
        for cell in board["cells"]:
            # Missing historical identity remains missing; never substitute.
            cell["asset_id"] = asset_map.get(cell["asset_id"], cell["asset_id"])


def verified_cell(cell, assets):
    asset = assets.get(cell["asset_id"], {})
    if (asset.get("kind") != "image" or not asset.get("server_path")
            or any(asset.get(k) != cell[k] for k in ("sha256", "width", "height"))):
        raise ValueError("参考板原图缺失或身份改变，请显式更换格子原图")
    return asset


def shot_cells(doc, shot, assets):
    links = shot.get(LINKS, {})
    if not links:
        return [], []
    index = {cell["id"]: cell for board in doc.get(FIELD, []) for cell in board["cells"]}
    result, errors = [], []
    for purpose in PURPOSES:
        if purpose not in links:
            continue
        cell = index[links[purpose]]
        try:
            verified_cell(cell, assets)
        except ValueError as error:
            errors.append(f"{purpose} · {cell['label'] or cell['id']}: {error}")
        else:
            result.append((purpose, cell))
    return result, errors


def prompt_hint(purpose, cell, native, asset):
    label = " ".join(str(cell["label"] or asset.get("name") or "").split())[:120].translate(_TAG_ESCAPE)
    suffix = f"（{label}）" if label else ""
    return f"{native}{suffix}：{PURPOSES[purpose]}。"


def _original(store, asset_id, digest):
    from .director_project import contained
    asset = store.asset(asset_id, verify=True)
    if asset.get("kind") != "image" or asset.get("sha256") != digest:
        raise ValueError("原图 SHA 或类型不匹配")
    return asset, contained(store.input_root, asset["server_path"])


def original_path(store, asset_id, digest):
    return _original(store, asset_id, digest)[1]


def inspect(store, project, board_id):
    from .director_project import identity, require_asset_binding, validate_project
    board_id = identity(board_id)
    project = validate_project(project)
    board = next((row for row in project["doc"].get(FIELD, []) if row["id"] == board_id), None)
    if board is None:
        raise ValueError("未找到这张参考板")
    index = {row["id"]: row for row in project["assets"]}
    rows = []
    for cell in board["cells"]:
        w, h = cell["width"], cell["height"]
        common = gcd(w, h)
        row = {**deepcopy(cell), "orientation": "landscape" if w > h else "portrait" if h > w else "square",
               "ratio": [w // common, h // common]}
        try:
            # Match compile_project: archived drafts may omit the local path,
            # but their asset identity and the cell's pinned dimensions must agree.
            aid = cell["asset_id"]
            if aid not in index:
                raise ValueError("参考板原图不在当前工程中")
            asset, _ = _original(store, aid, cell["sha256"])
            require_asset_binding(index[aid], asset)
            verified_cell(cell, {aid: asset})
            row["source_frame"] = asset.get("source_frame")
            row["available"] = True
        except (ValueError, OSError):
            row["available"] = False
        rows.append(row)
    return {"id": board_id, "purpose": board["purpose"], "cells": rows}


def render_sheet(store, view, page=0):
    from PIL import Image, ImageDraw, ImageOps
    if type(page) is not int or not 0 <= page < max(1, (len(view["cells"]) + 11)//12):
        raise ValueError("参考板预览页码无效")
    cells = view["cells"][page*12:(page+1)*12]
    canvas = Image.new("RGB", (896, max(512, 16 + ((len(cells)+2)//3)*224)), "#121820")
    ink = ImageDraw.Draw(canvas)
    for pos, cell in enumerate(cells):
        x, y = 16 + (pos%3)*292, 16 + (pos//3)*224
        ink.rectangle((x, y, x+278, y+204), fill="#26323e", outline="#65778a", width=1)
        image = None
        if cell["available"]:
            try:
                with Image.open(original_path(store, cell["asset_id"], cell["sha256"])) as source:
                    image = ImageOps.contain(ImageOps.exif_transpose(source).convert("RGB"), (270, 176),
                                             Image.Resampling.LANCZOS)
            except (ValueError, OSError):
                pass
        if image is not None:
            canvas.paste(image, (x+(279-image.width)//2, y+4+(176-image.height)//2))
        label = f"{page*12+pos+1:02d}   {cell['orientation']}   {cell['width']} x {cell['height']}"
        ink.text((x+8, y+185), label if image else f"{page*12+pos+1:02d}   MISSING ORIGINAL", fill="#eceff1")
    stream = BytesIO()
    canvas.save(stream, format="PNG")
    return stream.getvalue()
