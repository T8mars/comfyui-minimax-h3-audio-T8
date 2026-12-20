"""D1 persistent project and pure-CPU compiler. No model imports or queue access."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import threading
import time
import uuid

from .director_keyframes import FIELD as KEYFRAME_FIELD, keyframe_asset_ids, resolve_keyframes, shot_clock, validate_keyframes
from .director_controls import FIELD as CONTROL_FIELD, control_asset_ids, resolve_controls, validate_controls
from .director_sampling_settings import lora_interpretation, lora_strength
from . import director_cast as cast
from .director_reference_scope import (FIELD as SCOPE_FIELD, REFERENCE_ROLES,
                                       apply_reference_scopes, project_windows, validate_scopes)

SCHEMA = "t8.minimax_h3.director_project"
VERSION = 2
ALIAS = re.compile(r"@(image|video|audio)([0-9]+)\b")
NATIVE_MEDIA = re.compile(r"<(Picture|Video|Audio) ([0-9]+)>")
SCOPED_MEDIA_TOKEN = re.compile(ALIAS.pattern + "|" + NATIVE_MEDIA.pattern)
RATIOS = {"16:9", "9:16", "2:3", "1:1", "原图"}
_LOCK = threading.RLock()


class ProjectConflict(ValueError):
    pass


def identity(value):
    try:
        parsed = uuid.UUID(str(value))
    except (ValueError, TypeError, AttributeError) as error:
        raise ValueError("身份必须是稳定 UUID") from error
    if str(parsed) != str(value):
        raise ValueError("UUID 必须采用规范格式")
    return str(parsed)


def exact_generation_seed(value):
    """No bool/truncation/float rounding; keep valid Core uint64 and decimal API strings."""
    if type(value) is int:
        seed = value
    elif type(value) is str and re.fullmatch(r"[+-]?[0-9]+", value.strip()):
        seed = int(value.strip())
    elif type(value) is float and math.isfinite(value) and value.is_integer() and 0 <= value <= 2**53-1:
        seed = int(value)
    else:
        raise ValueError("种子必须是可精确表示的非负整数，不能用布尔值、小数或已失去精度的浮点数")
    if not 0 <= seed < 2**64:
        raise ValueError("种子超出 64 位无符号整数范围")
    return seed


def generation_project_intent(project):
    """Normalize known real-valued clocks for retries, not persisted bytes or extension fields."""
    normalized = deepcopy(project)
    if not isinstance(normalized, dict) or not isinstance(normalized.get("doc"), dict):
        return normalized

    def clocks(row, fields):
        if isinstance(row, dict):
            for key in fields:
                value = row.get(key)
                if (type(value) is float and math.isfinite(value)
                        and abs(value) <= 2**53-1 and value.is_integer()):
                    row[key] = int(value)

    doc = normalized["doc"]
    shots = doc.get("shots")
    if isinstance(shots, list):
        for shot in shots:
            if not isinstance(shot, dict):
                continue
            clocks(shot, ("duration", "manualDuration", "start", "end"))
            events = shot.get("events")
            if isinstance(events, list):
                for event in events:
                    clocks(event, ("start", "end"))
    return normalized


def canonical(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def sha(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def file_sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def contained(root, relative):
    root = Path(root).resolve()
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root) or candidate == root:
        raise ValueError("资产或项目路径越界")
    return candidate


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + str(uuid.uuid4()) + ".tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(canonical(value))
            stream.flush()
            os.fsync(stream.fileno())
        # Windows readers can briefly deny DELETE sharing even though they do
        # not modify the destination. Keep the same fsynced temporary payload
        # and atomic replace; at most 250ms scheduled backoff, never an unlink
        # or non-atomic write. Persistent ACL denials and other errors still fail.
        for delay in (0.01, 0.02, 0.04, 0.08, 0.1, None):
            try:
                os.replace(temporary, path)
                break
            except OSError as error:
                if delay is None or getattr(error, 'winerror', None) not in (5, 32, 33):
                    raise
                time.sleep(delay)
    finally:
        temporary.unlink(missing_ok=True)


def new_project():
    shot_id = str(uuid.uuid4())
    return {
        "schema": SCHEMA,
        "version": VERSION,
        "id": str(uuid.uuid4()),
        "title": "我的第一部短片",
        "revision": 0,
        "current": shot_id,
        "assets": [],
        "doc": {
            "global": "",
            "sharedRefs": [],
            "sharedRatio": True,
            "ratio": "16:9",
            "d3": {
                "semantic_bridge": {"enabled": False},
                "prompt_relay": {"enabled": False},
                "fast_h3_v2": {"enabled": False},
                "memory": {"low_vram": False, "chunk_ffn": False},
            },
            "generation": {
                "unet": "auto",
                "clip": "auto",
                "video_vae": "auto",
                "audio_vae": "auto",
                "lora_mode": "auto",
                "loras": [],
                "resolution_mp": "auto",
            },
            "sampling": {"mode": "single"},
            "shots": [
                {
                    "id": shot_id,
                    "name": "开场",
                    "mode": "text",
                    "samplingInherit": True,
                    "sound": "native",
                    "writingMode": "simple",
                    "simplePrompt": "",
                    "prompt": "",
                    "events": [],
                    "refs": [],
                    "tray": [],
                    "first": None,
                    "last": None,
                    "audio": None,
                    "start": 0,
                    "end": 0,
                    "duration": 4,
                    "manualDuration": 4,
                    "autoDuration": True,
                    "ratio": "16:9",
                    "ownRatio": "16:9",
                    "d3": {
                        "semantic_bridge": {"enabled": False},
                        "prompt_relay": {"enabled": False},
                        "fast_h3_v2": {"enabled": False},
                        "memory": {"low_vram": False, "chunk_ffn": False},
                    },
                    "d3Inherit": True,
                    "rev": 1,
                }
            ],
        },
    }


def _number(value, label, minimum=0):
    try:
        valid = type(value) in (int, float) and math.isfinite(value) and value >= minimum
    except OverflowError:  # An imported JSON integer need not fit a binary64 clock.
        valid = False
    if not valid:
        raise ValueError(f"{label} 必须是有效数字且 ≥ {minimum}")
    return value


def generation_settings(doc):
    """Normalize a saved selection without mutating old project snapshots."""
    raw = doc.get("generation") or {}
    if not isinstance(raw, dict):
        raise ValueError("模型与 LoRA 配置必须是对象")
    result = {key: raw.get(key) or "auto" for key in ("unet", "clip", "video_vae", "audio_vae")}
    for key, value in result.items():
        if not isinstance(value, str):
            raise ValueError(f"模型配置 {key} 必须是文字")
    legacy = raw.get("lora", "auto")
    legacy = [legacy] if isinstance(legacy, str) else legacy
    if not isinstance(legacy, list) or not all(isinstance(v, str) for v in legacy):
        raise ValueError("旧 LoRA 配置无效")
    mode = raw.get("lora_mode", "manual" if any(v not in ("auto", "none") for v in legacy) else "none" if legacy == ["none"] else "auto")
    if mode not in ("auto", "none", "manual"):
        raise ValueError("LoRA 模式无效")
    rows = raw.get("loras", [{"name": v, "strength": raw.get("lora_strength", 1.0), "enabled": True} for v in legacy if v not in ("auto", "none")])
    if not isinstance(rows, list):
        raise ValueError("LoRA 必须是列表")
    result.update(lora_mode=mode, loras=[])
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("name"), str) or not isinstance(row.get("enabled", True), bool):
            raise ValueError("LoRA 条目需要模型名称、强度和启用开关")
        strength = lora_strength(row.get("strength", 1.0))
        if mode == "manual" and row.get("enabled", True) and not row["name"]:
            raise ValueError("请选择已启用条目的 LoRA 文件")
        result["loras"].append({"name": row["name"], "strength": strength, "enabled": row.get("enabled", True),
                                **({"id": deepcopy(row["id"])} if "id" in row else {}),
                                **lora_interpretation(row)})
    mp = raw.get("resolution_mp", "auto")
    if mp != "auto":
        try:
            mp = float(mp)
        except (TypeError, ValueError) as error:
            raise ValueError("总像素 MP 必须是数字") from error
        _number(mp, "总像素 MP", 0.001024)
    result["resolution_mp"] = mp
    return result


def director_canvas(fraction, megapixels="auto"):
    if not math.isfinite(fraction) or fraction <= 0:
        raise ValueError("画幅比例必须为正数")
    if megapixels == "auto":
        height = 768 if fraction <= 1 else max(32, round(768 / fraction / 32) * 32)
        width = max(32, round(height * fraction / 32) * 32)
    else:
        area = _number(megapixels, "总像素 MP", 0.001024) * 1_000_000
        # Same 32-pixel spatial grid as H3 conditioning/empty joint AV latent.
        width = max(32, math.floor(math.sqrt(area * fraction) / 32 + 0.5) * 32)
        height = max(32, math.floor(math.sqrt(area / fraction) / 32 + 0.5) * 32)
    if max(width, height) > 8192:
        raise ValueError("计算后的尺寸超出导演台图像预处理范围（单边 8192）；请减小 MP 或调整画幅")
    return width, height


def validate_source_frame(value):
    """Portable provenance, not a signature or proof of imported media ancestry."""
    if (not isinstance(value, dict) or set(value) != {'media_sha256', 'frame', 'fps'}
            or not isinstance(value.get('media_sha256'), str)
            or not re.fullmatch('[0-9a-f]{64}', value['media_sha256'])
            or type(value.get('frame')) is not int or not 0 <= value['frame'] <= 2**53-1
            or type(value.get('fps')) not in (int, float)
            or not math.isfinite(value['fps']) or not 0 < value['fps'] <= 1000):
        raise ValueError('取帧来源必须包含有效视频SHA、整数帧号和帧率')
    return deepcopy(value)


def validate_project(value):
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError("不是导演台 project.json；未知工作流请保留原图并返回画布")
    project = deepcopy(value)
    version = project.get("version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise ValueError("项目版本必须是整数")
    # Explicit, lossless migration of the first development envelope; no prose parsing.
    if version == 0:
        project["version"] = VERSION
        project.setdefault("title", "我的短片")
        project.setdefault("assets", [])
        project.setdefault("revision", 0)
        project["doc"].setdefault("sampling", {"mode": "single"})
    elif version == 1:
        project["version"] = VERSION
        project["doc"].setdefault("sampling", {"mode": "single"})
    elif version != VERSION:
        raise ValueError(f"不支持项目版本 {version}，请保留原文件")
    identity(project.get("id"))
    revision = project.get("revision")
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
        raise ValueError("revision 必须是非负整数")
    if not isinstance(project.get("title"), str) or len(project["title"]) > 200:
        raise ValueError("项目名称须是最多200字的文字")
    doc = project.get("doc")
    if (
        not isinstance(doc, dict)
        or not isinstance(doc.get("shots"), list)
        or not doc["shots"]
    ):
        raise ValueError("至少保留一个镜头")
    if (
        not isinstance(doc.get("global"), str)
        or not isinstance(doc.get("sharedRatio"), bool)
        or doc.get("ratio") not in RATIOS
    ):
        raise ValueError("全片文字／画幅配置无效")
    if doc.get("d3") is not None and not isinstance(doc.get("d3"), dict):
        raise ValueError("全片 D3 配置必须是对象")
    generation = doc.get("generation")
    if generation is not None and not isinstance(generation, dict):
        raise ValueError("模型与 LoRA 配置必须是对象")
    if generation:
        for field in ("unet", "clip", "video_vae", "audio_vae"):
            if field in generation and not isinstance(generation[field], str):
                raise ValueError(f"模型配置 {field} 必须是文字")
        if "lora" in generation:
            value = generation["lora"]
            if not isinstance(value, (str, list)) or (isinstance(value, list) and not all(isinstance(item, str) for item in value)):
                raise ValueError("模型配置 lora 必须是文字或文字列表")
        if "lora_strength" in generation:
            lora_strength(generation["lora_strength"])
        generation_settings(doc)
    from .director_sampling_settings import effective_sampling, normalize_sampling
    normalize_sampling(doc.get("sampling"))
    ids = []
    for shot in doc["shots"]:
        ids.append(identity(shot.get("id")))
        if cast.FIELD in shot:
            cast.validate(shot[cast.FIELD], identity)
        if "transitionBinding" in shot:
            from .director_transition import validate_binding
            validate_binding(shot["transitionBinding"])
        validate_keyframes(shot.get(KEYFRAME_FIELD), identity)
        validate_controls(shot.get(CONTROL_FIELD), identity)
        effective_sampling(doc, shot)
        if shot.get("mode") not in {"text", "first", "ends", "refs"} or shot.get(
            "sound"
        ) not in {"native", "voice", "record"}:
            raise ValueError("镜头画面或声音意图无效")
        if shot.get("writingMode") not in {"simple", "advanced"}:
            raise ValueError("提示词写法无效")
        for field in ("simpleInitialized", "advancedInitialized"):
            if field in shot and type(shot[field]) is not bool:
                raise ValueError(f"{field} 必须是布尔值")
        for field in ("name", "prompt", "simplePrompt"):
            if not isinstance(shot.get(field), str):
                raise ValueError(f"{field} 必须是文字")
        for field in ("duration", "manualDuration"):
            _number(shot.get(field), field, 0.001)
        for field in ("start", "end"):
            _number(shot.get(field), field)
        if (
            shot.get("ratio") not in RATIOS
            or shot.get("ownRatio") not in RATIOS
            or not isinstance(shot.get("autoDuration"), bool)
        ):
            raise ValueError("镜头画幅或自动时长无效")
        if "d3Inherit" in shot and not isinstance(shot["d3Inherit"], bool):
            raise ValueError("镜头 D3 全局继承开关无效")
        if shot.get("d3") is not None and not isinstance(shot.get("d3"), dict):
            raise ValueError("镜头 D3 配置必须是对象")
        for field in ("first", "last", "audio", "selected"):
            if shot.get(field) is not None:
                identity(shot[field])
        for field in ("tray", "refs"):
            if not isinstance(shot.get(field), list):
                raise ValueError(f"{field} 必须是资产列表")
            for asset_id in shot[field]:
                identity(asset_id)
        if not isinstance(shot.get("events"), list):
            raise ValueError("events 必须是列表")
        event_ids = []
        for event in shot["events"]:
            event_ids.append(identity(event.get("id")))
            _number(event.get("start"), "event.start")
            _number(event.get("end"), "event.end")
            if not isinstance(event.get("text"), str):
                raise ValueError("事件文字无效")
        if len(event_ids) != len(set(event_ids)):
            raise ValueError("时间事件 UUID 重复")
    if len(ids) != len(set(ids)) or project.get("current") not in ids:
        raise ValueError("镜头 UUID 重复或当前镜头不存在")
    if not isinstance(doc.get("sharedRefs"), list):
        raise ValueError("sharedRefs 必须是列表")
    for asset_id in doc["sharedRefs"]:
        identity(asset_id)
    assets = project.get("assets")
    if not isinstance(assets, list):
        raise ValueError("assets 必须是资产清单")
    asset_ids = [identity(a.get("id")) for a in assets if isinstance(a, dict)]
    if len(asset_ids) != len(assets) or len(asset_ids) != len(set(asset_ids)):
        raise ValueError("资产 UUID 无效或重复")
    for asset in assets:
        if 'source_frame' in asset:
            validate_source_frame(asset['source_frame'])
            if asset.get('kind') != 'image':
                raise ValueError('取帧来源只能用于图片素材')
    from .director_creation import validate_project_library
    validate_project_library(project, validate_project, new_project)
    from .director_radar import validate_fields
    validate_fields(project)
    from .director_scene_continuity import FIELD as CONTINUITY_FIELD, validate_ledger
    if CONTINUITY_FIELD in doc:
        validate_ledger(doc[CONTINUITY_FIELD])
    from .director_reference_board import validate as validate_reference_boards
    validate_reference_boards(project, identity)
    if SCOPE_FIELD in doc:
        validate_scopes(doc[SCOPE_FIELD], identity)
    if 'rhythmCutDraft' in doc:
        from .director_rhythm_film import validate_draft
        validate_draft(doc['rhythmCutDraft'])
    canonical(
        project
    )  # Reject NaN even in extra fields; unknown fields otherwise preserved.
    return project


def referenced_assets(project, *, evidence_context=None, include_controls=True):
    result = set(project["doc"]["sharedRefs"])
    for shot in project["doc"]["shots"]:
        result.update(shot["tray"] + shot["refs"])
        result.update(keyframe_asset_ids(shot))
        result.update(cast.asset_ids(shot))
        if include_controls:
            result.update(control_asset_ids(shot))
        result.update(shot[key] for key in ("first", "last", "audio") if shot.get(key))
        selected = shot.get("selected")
        # Previewing a control-only draft must not turn it into an ordinary
        # generation dependency. Genuine first/ref/tray/audio uses above stay
        # strict, and old projects without controls keep their exact behavior.
        if selected and (include_controls or selected not in control_asset_ids(shot)):
            result.add(selected)
        if shot.get('sourceEvidence'):
            from .director_radar import _packet_media
            result.update(row['asset_id'] for row in _packet_media(shot['sourceEvidence']['packet']))
    from .director_radar import dependency_media
    result.update(dependency_media(evidence_context or project, project['doc']['shots']))
    return result


def require_asset_binding(declared, registered):
    """A portable project can omit legacy metadata, but cannot replace claimed bytes by UUID."""
    for field in ("sha256", "size", "kind"):
        value = declared.get(field)
        # The v0/v1 formats did not require a file digest or size.
        if value is None or (field == "size" and type(value) is int and value == 0):
            continue
        if type(value) is not type(registered.get(field)) or value != registered.get(field):
            raise ValueError("项目素材声明与本地登记的内容不一致；请按文件内容重新关联")


def inspect_reconnection(project, old_id, uploaded, store):
    """Compare one user-selected upload with the content pinned by this project."""
    project = validate_project(project)
    old_id, next_id = identity(old_id), identity(uploaded.get("id"))
    current_assets = {row["id"]: row for row in project["assets"]}
    old = current_assets.get(old_id)
    if old is None:
        raise ValueError("原素材不在本项目；没有修改素材引用")
    new = store.asset(next_id, verify=True)
    if uploaded.get("sha256") != new["sha256"] or uploaded.get("size") != new["size"]:
        raise ValueError("所选文件已变化；请重新选择")
    if old.get("kind") is not None and old["kind"] != new["kind"]:
        raise ValueError("重新关联须使用同一种媒体")
    fields = ("name", "kind", "sha256", "size", "width", "height", "duration", "has_audio")
    digest = old.get("sha256")
    known = isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest)
    relation = "exact" if known and digest == new["sha256"] else "different" if known else "legacy_unverified"
    return {"project_id": project["id"], "old_id": old_id, "new_id": next_id, "relation": relation,
            "old": {key: old.get(key) for key in fields}, "new": {key: new.get(key) for key in fields},
            "matching_name": old.get("name") == new["name"], "changed_reference_bytes": relation != "exact"}


class ProjectStore:
    def __init__(self, user_root, input_root):
        self.root = Path(user_root).resolve() / "t8_director"
        self.input_root = Path(input_root).resolve()

    def _path(self, project_id):
        return contained(self.root, f"projects/{identity(project_id)}.json")

    def load(self, project_id):
        with _LOCK:
            return validate_project(
                json.loads(self._path(project_id).read_text(encoding="utf-8"))
            )

    def list(self):
        result = []
        with _LOCK:
            for path in sorted(
                (self.root / "projects").glob("*.json"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            ):
                try:
                    project = self.load(path.stem)
                    result.append(
                        {key: project[key] for key in ("id", "title", "revision")}
                    )
                except (ValueError, OSError):
                    result.append(
                        {"id": path.stem, "error": "项目损坏，请保留文件并恢复备份"}
                    )
        return result

    def asset(self, asset_id, verify=False, allow_missing=False):
        asset_id = identity(asset_id)
        manifest = contained(self.root, f"assets/{asset_id}.json")
        asset = json.loads(manifest.read_text(encoding="utf-8"))
        if asset.get("id") != asset_id:
            raise ValueError("资产身份损坏")
        if 'source_frame' in asset:
            validate_source_frame(asset['source_frame'])
        path = contained(self.input_root, asset["server_path"])
        if not path.is_file():
            if allow_missing:
                return {**asset, "missing": True}
            raise ValueError("服务端素材已缺失，请重新上传并显式重连")
        if path.stat().st_size != asset["size"] or (
            verify and file_sha(path) != asset["sha256"]
        ):
            if allow_missing:
                return {**asset, "missing": True, "unavailable_reason": "bytes_changed"}
            raise ValueError("服务端素材字节改变，请重新上传并显式重连")
        return asset

    def register_asset(self, path, asset_id, original_name, *, source_frame=None):
        """Only server-generated paths are accepted; metadata derived from actual bytes."""
        asset_id = identity(asset_id)
        if source_frame is not None:
            source_frame = validate_source_frame(source_frame)
        expected = contained(self.input_root, f"t8_director/{asset_id}")
        path = Path(path).resolve()
        if path.parent != expected or not path.is_file():
            raise ValueError("上传路径不属于该资产")
        name = Path(str(original_name).replace("\\", "/")).name[:200]
        asset = {
            "id": asset_id,
            "name": name,
            "server_path": path.relative_to(self.input_root).as_posix(),
            "sha256": file_sha(path),
            "size": path.stat().st_size,
            "width": 0,
            "height": 0,
            "duration": 0,
            "has_audio": False,
        }
        from PIL import Image, ImageOps

        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                upright = ImageOps.exif_transpose(image)
                asset.update(kind="image", width=upright.width, height=upright.height)
        except (OSError, ValueError):
            from .director_media import metadata

            asset.update(metadata(path))
        if source_frame is not None:
            if asset['kind'] != 'image':
                raise ValueError('取帧来源只能用于图片素材')
            asset['source_frame'] = source_frame
        with _LOCK:
            manifest = contained(self.root, f"assets/{asset_id}.json")
            if manifest.exists():
                raise ProjectConflict("资产 UUID 已存在，不允许覆盖")
            atomic_json(manifest, asset)
        return asset

    def prepare_image(self, asset_id, width, height):
        from PIL import Image, ImageOps

        if (
            width % 32
            or height % 32
            or not 32 <= width <= 8192
            or not 32 <= height <= 8192
        ):
            raise ValueError("输入预览尺寸必须是32对齐的32–8192像素")
        asset = self.asset(asset_id, verify=True)
        if asset["kind"] != "image":
            raise ValueError("只有图片支持首尾输入预处理")
        target = contained(
            self.input_root, f"t8_director/{asset_id}/fit_{width}_{height}.png"
        )
        receipt_path = target.with_suffix(".json")
        policy = "contain_letterbox_lanczos_rgb_exif"
        # Derived CPU file only, never overwrites the uploaded original. Deterministic letterbox.
        with _LOCK:
            if target.exists() and receipt_path.exists():
                receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                if (
                    receipt.get("source_sha256") != asset["sha256"]
                    or receipt.get("policy") != policy
                    or receipt.get("width") != width
                    or receipt.get("height") != height
                    or receipt.get("sha256") != file_sha(target)
                ):
                    raise ValueError("预处理缓存身份或字节损坏，请显式重连素材")
            else:
                with Image.open(
                    contained(self.input_root, asset["server_path"])
                ) as image:
                    upright = ImageOps.exif_transpose(image).convert("RGB")
                    fitted = ImageOps.contain(
                        upright, (width, height), Image.Resampling.LANCZOS
                    )
                    canvas = Image.new("RGB", (width, height), (0, 0, 0))
                    canvas.paste(
                        fitted,
                        ((width - fitted.width) // 2, (height - fitted.height) // 2),
                    )
                    temporary = target.with_name(
                        target.name + "." + str(uuid.uuid4()) + ".tmp"
                    )
                    try:
                        canvas.save(temporary, format="PNG")
                        os.replace(temporary, target)
                    finally:
                        temporary.unlink(missing_ok=True)
                atomic_json(
                    receipt_path,
                    {
                        "source_sha256": asset["sha256"],
                        "policy": policy,
                        "width": width,
                        "height": height,
                        "sha256": file_sha(target),
                    },
                )
            with Image.open(target) as image:
                if image.size != (width, height):
                    raise ValueError("预处理缓存尺寸损坏")
        return {
            "server_path": target.relative_to(self.input_root).as_posix(),
            "sha256": file_sha(target),
            "width": width,
            "height": height,
            "policy": policy,
            "source_sha256": asset["sha256"],
        }

    def save(self, project, expected_revision):
        project = validate_project(project)
        if (
            isinstance(expected_revision, bool)
            or not isinstance(expected_revision, int)
            or expected_revision < 0
        ):
            raise ValueError("expected_revision 必须是非负整数")
        if expected_revision != project["revision"]:
            raise ProjectConflict("提交 revision 与读取版本不一致")
        with _LOCK:
            path = self._path(project["id"])
            previous = self.load(project['id']) if path.exists() else None
            current = previous['revision'] if previous else 0
            if current != expected_revision:
                raise ProjectConflict(
                    f"另一标签已保存（服务端版本 {current}）；保留本地草稿，另存副本或重新载入"
                )
            if previous is not None:
                from .director_radar import validate_history_progress
                validate_history_progress(previous, project)
            # Client metadata is never trusted as a filesystem or media authority.
            # Control selections are editable drafts, not executable authority.
            # Preserve missing control-only sources for explicit reconnection;
            # a simultaneous first/ref/tray use retains its existing checks.
            referenced = referenced_assets(project, include_controls=False)

            def saved_asset(asset):
                try:
                    used = asset["id"] in referenced
                    actual = self.asset(asset["id"], allow_missing=not used)
                    try:
                        require_asset_binding(asset, actual)
                    except ValueError:
                        if used:
                            raise
                        # Keep the portable name, kind and content identity for
                        # an intentional rebind, never the other file's path.
                        binding = {k: asset[k] for k in ("id", "name", "kind", "sha256", "size") if k in asset}
                        return {**binding, "server_path": None, "missing": True,
                                "unavailable_reason": "project_binding_mismatch"}
                    return actual
                except FileNotFoundError:
                    if asset["id"] in referenced:
                        raise ValueError("服务端素材清单已缺失，请显式重连") from None
                    # Imported/retired library metadata is non-executable: never trust its path.
                    return {
                        "id": asset["id"],
                        "name": str(asset.get("name", "缺失素材"))[:200],
                        "kind": asset.get("kind"),
                        "width": 0,
                        "height": 0,
                        "duration": 0,
                        "server_path": None,
                        "sha256": None,
                        "size": 0,
                        "missing": True,
                        "retired": True,
                        "unavailable_reason": "manifest_missing",
                    }

            project["assets"] = [saved_asset(a) for a in project["assets"]]
            project["revision"] = current + 1
            atomic_json(path, project)
        return project


def _control_stages(doc, shot):
    from .director_sampling_settings import effective_sampling
    sampling = effective_sampling(doc, shot)
    if sampling["mode"] == "single" or (
        sampling["mode"] == "hyperflow" and sampling["variant"] == "single8"
    ):
        return ("single",)
    if sampling["mode"] == "hyperflow" and sampling.get(
        "stage_checkpoint", {}
    ).get("mode") == "resume_tail":
        # The frozen HEAD owns LOW; only the current TAIL is executed.
        return ("high",)
    return ("low", "high")


def compile_project(value, store=None, *, shot_id=None, candidate_context=None):
    from .director_sampling_settings import effective_sampling
    project = validate_project(value)
    project_sha256 = sha(project)
    candidate_project = validate_project(candidate_context) if candidate_context is not None else deepcopy(project)
    if candidate_project['id'] != project['id'] or candidate_project['revision'] != project['revision']:
        raise ValueError('候选编译上下文必须属于同一工程版本')
    shot_positions = {
        shot["id"]: (index, shot["name"])
        for index, shot in enumerate(project["doc"]["shots"], 1)
    }
    if shot_id is not None:
        selected = next((shot for shot in project["doc"]["shots"] if shot["id"] == shot_id), None)
        if selected is None:
            raise ValueError("请选择项目内有效的镜头 UUID")
        # validate_project deep-copies: selection must not delete the saved draft.
        project["doc"]["shots"] = [selected]
        project["current"] = shot_id
    assets = {a["id"]: a for a in project["assets"]}
    errors, warnings, shots = [], [], []
    verified_assets = set()
    referenced = referenced_assets(project, evidence_context=candidate_project, include_controls=False)
    for selected_shot in project["doc"]["shots"]:
        for stage in _control_stages(project["doc"], selected_shot):
            referenced.update(control_asset_ids(selected_shot, active=True, stage=stage))
    for asset_id in assets:
        if store:
            try:
                actual = store.asset(asset_id, verify=True)
                require_asset_binding(assets[asset_id], actual)
                assets[asset_id] = actual
                verified_assets.add(asset_id)
            except (ValueError, OSError) as error:
                (errors if asset_id in referenced else warnings).append(
                    {"asset_id": asset_id, "message": str(error)}
                )
                assets[asset_id] = {**assets[asset_id], "server_path": None}
        asset = assets[asset_id]
        if asset.get("kind") not in {"image", "video", "audio"}:
            (errors if shot_id is None or asset_id in referenced else warnings).append(
                {"asset_id": asset_id, "message": "资产种类无效"}
            )
    doc = project["doc"]
    scopes = validate_scopes(doc.get(SCOPE_FIELD, []), identity)
    full_assets = {item["id"]: item for item in candidate_project["assets"]}
    full_assets.update(assets)
    full_shots = candidate_project["doc"]["shots"]
    scope_windows = project_windows(full_shots, full_assets) if scopes else {}
    known_scope_shots = {item["id"] for item in full_shots} if scopes else set()
    if scopes:
        for aid, row in scopes.items():
            removed_shots = (set(row.get("shot_ids", ())) | set(row.get("mute_audio_shots", ()))) - known_scope_shots
            if removed_shots or aid not in full_assets:
                warnings.append({"asset_id": aid, "field": SCOPE_FIELD,
                    "message": "参考范围中有已移除的素材或镜头；保留原 UUID，不自动换绑，请在参考范围里修订。"})
    timeline_start = 0
    for shot in doc["shots"]:
        sid = shot["id"]

        def fail(message, field="source"):
            number, name = shot_positions[sid]
            errors.append({"shot_id": sid, "shot_number": number, "shot_name": name, "field": field, "message": message})

        transition_binding = None
        if "transitionBinding" in shot:
            from .director_transition import verify_transition
            try:
                transition_binding = verify_transition(candidate_project, shot, assets, store)
                if transition_binding is None:
                    warnings.append({"shot_id": sid, "field": "transitionBinding",
                                     "message": "本次只检查过渡镜草稿，未核验服务端冻结来源。"})
            except (FileNotFoundError, OSError, ValueError, KeyError, TypeError) as error:
                fail(f"过渡镜来源已旧或不可核验：{error}。请重新取左右端点，或解除来源绑定后手动使用图片。", "transitionBinding")

        try:
            clock = shot_clock(shot, assets)
        except ValueError as error:
            fail(str(error), "timing")
            clock = shot_clock({**shot, "manualDuration": .001, "autoDuration": False, "sound": "native"})
        duration = clock["requested_seconds"]
        active_events = shot["events"] if shot["writingMode"] == "advanced" else []
        shared = list(dict.fromkeys(doc["sharedRefs"]))
        middle = []
        if shot.get(KEYFRAME_FIELD):
            try:
                middle = resolve_keyframes(shot, assets, clock=clock)
            except ValueError as error:
                fail(str(error), KEYFRAME_FIELD)
        tray = list(
            dict.fromkeys(
                shared
                + shot["tray"]
                + [x for x in (shot.get("first"), shot.get("last")) if x]
                + shot["refs"]
                + ([shot["audio"]] if shot.get("audio") else [])
                + keyframe_asset_ids(shot)
                + cast.asset_ids(shot)
            )
        )
        if any(x not in assets for x in tray):
            fail("有素材身份缺失；重新上传后使用重连，不得悄悄换图")
        alias_counts = {"image": 0, "video": 0, "audio": 0}
        alias_to_id = {}
        for aid in tray:
            if aid not in assets or assets[aid].get("kind") not in alias_counts:
                continue
            kind = assets[aid]["kind"]
            alias_counts[kind] += 1
            alias_to_id[f"@{kind}{alias_counts[kind]}"] = aid
        saved_aliases = project.get("aliasMaps", {}).get(sid)
        if saved_aliases is not None and saved_aliases != alias_to_id:
            fail("素材别名与稳定身份不一致，拒绝重定向引用")
        refs = list(
            dict.fromkeys(shared + (shot["refs"] if shot["mode"] != "text" else []))
        )
        from .director_reference_board import LINKS as BOARD_LINKS, prompt_hint, shot_cells
        board_cells, board_errors = shot_cells(doc, shot, assets)
        for message in board_errors:
            fail(message, BOARD_LINKS)
        for _, cell in board_cells:
            aid = cell["asset_id"]
            if aid in (shot.get("first") if shot["mode"] in {"first", "ends"} else None,
                       shot.get("last") if shot["mode"] == "ends" else None) or aid in keyframe_asset_ids(shot):
                fail("参考板原图也是时序关键帧；请为参考板选择独立图片", BOARD_LINKS)
            elif aid not in refs:
                refs.append(aid)
        first = shot.get("first") if shot["mode"] in {"first", "ends"} else None
        last = shot.get("last") if shot["mode"] == "ends" else None
        role_refs, cast_hidden = cast.sources(shot, assets, {first, last, *keyframe_asset_ids(shot)}, fail)
        refs.extend(aid for aid in role_refs if aid not in refs)
        recording_middle = shot["sound"] == "record" and shot["mode"] == "first" and first
        if middle and not (first and (last or recording_middle)):
            fail("中间关键帧需要首尾模式的首帧和尾帧，或原音驱动的首帧模式；请补全端点或关闭中间图", KEYFRAME_FIELD)
        if shot["mode"] == "first" and not first:
            fail("请添加首帧")
        if shot["mode"] == "ends" and not last:
            fail("请添加尾帧（首帧可留空作仅尾帧）")
        if shot["mode"] == "refs" and not refs and shot["sound"] not in {"voice", "record"}:
            fail("请分配参考素材")
        selected_audio = shot.get("audio") if shot["sound"] != "native" else None
        if shot["sound"] != "native" and (
            not selected_audio or assets.get(selected_audio, {}).get("kind") != "audio"
        ):
            fail("请选择已上传的音频素材", "audio")
        if selected_audio and (
            shot["end"] <= shot["start"]
            or shot["end"] > assets.get(selected_audio, {}).get("duration", 0) + 0.001
        ):
            fail("录音选区无效", "audio")
        if shot["sound"] == "record" and selected_audio in refs:
            refs.remove(
                selected_audio
            )  # Explicit drive slot, not a duplicate independent ref.
        if shot["sound"] == "voice" and selected_audio and selected_audio not in refs:
            refs.append(selected_audio)
        if shot["sound"] == "record":
            refs = [aid for aid in refs if aid != first]
            # The native factory accepts source audio alongside exact frames
            # and reference media. Visual-mode endpoints and actual media
            # contracts remain checked independently of this audio choice.
        typed = {"image": [], "video": [], "audio": []}
        for aid in refs:
            kind = assets.get(aid, {}).get("kind")
            if kind in typed:
                typed[kind].append(aid)
        media, id_to_native = [], {}
        timeline_images = ([(first, "first_frame", None, clock["delivery_start_frame"])] if first else [])
        timeline_images += [(item["asset_id"], "middle_keyframe", item["id"], item["frame_index"]) for item in middle]
        timeline_images += ([(last, "last_frame", None, clock["delivery_end_frame"] - 1)] if last else [])
        timeline_images.sort(key=lambda item: item[3])
        picture_entries = [(aid, role, uid) for aid, role, uid, _ in timeline_images]
        picture_entries += [(aid, "ref_image", None) for aid in typed["image"]]
        pictures = [aid for aid, _, _ in picture_entries]
        original_canvas_picture = pictures[0] if pictures else None
        for index, (aid, role, keyframe_id) in enumerate(picture_entries, 1):
            if assets.get(aid, {}).get("kind") != "image":
                fail("首尾或图片参考不是图片")
            native = f"<Picture {index}>"
            id_to_native.setdefault(aid, native)
            media.append({"asset_id": aid, "role": role, "native": native})
            if keyframe_id:
                media[-1]["keyframe_id"] = keyframe_id
        audio_ordinal = 0
        for index, aid in enumerate(typed["video"], 1):
            native = f"<Video {index}>"
            id_to_native[aid] = native
            media.append({"asset_id": aid, "role": "ref_video", "native": native})
            if assets[aid].get("has_audio"):
                audio_ordinal += 1
                media.append(
                    {
                        "asset_id": aid,
                        "role": "ref_video_audio",
                        "native": f"<Audio {audio_ordinal}>",
                    }
                )
        if shot["sound"] == "record" and selected_audio:
            audio_ordinal += 1
            id_to_native[selected_audio] = f"<Audio {audio_ordinal}>"
            media.append(
                {
                    "asset_id": selected_audio,
                    "role": "drive_audio",
                    "native": id_to_native[selected_audio],
                }
            )
        for aid in typed["audio"]:
            audio_ordinal += 1
            native = f"<Audio {audio_ordinal}>"
            id_to_native[aid] = native
            media.append({"asset_id": aid, "role": "ref_audio", "native": native})
        # Native tags refer to the full slot layout, before any per-shot muting.
        full_slots = {item["native"]: item["asset_id"] for item in media}
        literal_slots = {}
        original_refs = bool(refs)
        scope_info = None
        if scopes or cast_hidden:
            old_native = id_to_native.copy()
            window = scope_windows.get(sid)
            media, remap, decisions = apply_reference_scopes(
                media, scopes, sid, window, hidden=cast_hidden,
                keep_voice=selected_audio if shot["sound"] == "voice" else None)
            if decisions:
                scope_info = {"clock": "project_delivery_24fps", "window": list(window) if window else None,
                              "boundary": "whole_shot", "state": "compiled_inputs_not_gpu",
                              "decisions": decisions, "omitted_prompt_tokens": [],
                              "delivery_audio_asset_id": selected_audio if shot["sound"] == "record" else None}
                for row in decisions:
                    if row["role"] == "ref_video_audio":
                        continue  # A paired track shares the video decision.
                    aid = row["asset_id"]
                    name = assets[aid].get("name") or aid
                    if row["state"] == "partial":
                        fail(f"「{name}」的参考范围只覆盖第 {shot_positions[sid][0]} 镜的一部分。"
                             "当前后端每镜只提交一次引用；请按完整镜头边界调整范围或拆镜，不会自动裁参考。",
                             SCOPE_FIELD)
                    elif row["state"] == "clock_unavailable":
                        fail(f"「{name}」的全片帧范围无法计算：请修复本镜或之前镜头的交付时长，或改用按镜头范围。",
                             SCOPE_FIELD)
                    elif row["state"] == "selected_voice":
                        warnings.append({"shot_id": sid, "asset_id": aid, "field": SCOPE_FIELD,
                            "message": f"「{name}」在本镜为明确选择的参考声线；此用途不按通用参考范围关闭。"})
                id_to_native = {aid: remap[tag] for aid, tag in old_native.items() if remap[tag] is not None}
                active_refs = {item["asset_id"] for item in media if item["role"] in REFERENCE_ROLES}
                refs = [aid for aid in refs if aid in active_refs]
                typed = {kind: [aid for aid in ids if aid in active_refs] for kind, ids in typed.items()}
        for kind, limit in (("image", 9), ("video", 3), ("audio", 3)):
            if len(typed[kind]) > limit:
                fail(f"参考{kind}超过原生槽 {limit}；请调整用途，素材不截断")
        for aid in typed["video"]:
            if assets[aid].get("duration", 0) < 2:
                fail("参考视频需至少2秒，当前配方按24fps准备；超15秒仅提示、不设置上限")
            elif assets[aid]["duration"] > 15:
                warnings.append({
                    "shot_id": sid, "asset_id": aid,
                    "message": "参考视频超过训练建议15秒；不截断禁止，内存与质量需后续实测",
                })
        for aid in dict.fromkeys(item["asset_id"] for item in media):
            asset = assets.get(aid, {})
            if asset.get("stream_notice"):
                action = ("请在登记外部成片的转换预览中明确选择画轨、伴音与下混，再另存为本镜参考素材。"
                          if asset.get("kind") == "video" else "请先按音轨与源布局导出所需的单声道或立体声。")
                warnings.append({"shot_id": sid, "asset_id": aid,
                    "message": f"「{asset.get('name') or aid}」含多轨、封面或多声道；直接加载可能选错轨或丢失中置对白。" + action})
        for item in media:
            item["server_path"] = assets.get(item["asset_id"], {}).get("server_path")
            item["sha256"] = assets.get(item["asset_id"], {}).get("sha256")

        def translate(text):
            for match in NATIVE_MEDIA.finditer(text):
                tag = match.group(0)
                if tag in full_slots:
                    literal_slots[tag] = full_slots[tag]
            if "@missing_" in text:
                fail("文字引用素材已移除，请显式修正 missing 引用", "prompt")

            def replacement(match):
                token = match.group(0)
                aid = alias_to_id.get(token)
                native = id_to_native.get(aid)
                if native is None:
                    fail(f"{token} 没有生效用途，请先分配首尾／参考／声音用途")
                    return token
                return native

            if scope_info is not None:
                # A literal native tag belongs to its saved full-layout slot,
                # not to whichever asset happens to reuse that number today.
                def scoped_replacement(match):
                    token = match.group(0)
                    if token.startswith("@"):
                        aid = alias_to_id.get(token)
                        old = old_native.get(aid)
                        if old is None:
                            return replacement(match)
                    else:
                        old = token
                        if old not in remap:
                            fail(f"{token} 没有对应的已分配素材槽，请核对引用", "prompt")
                            return token
                    new = remap[old]
                    if new is None:
                        if token not in scope_info["omitted_prompt_tokens"]:
                            scope_info["omitted_prompt_tokens"].append(token)
                        return ""
                    return new

                return SCOPED_MEDIA_TOKEN.sub(scoped_replacement, text)

            translated = ALIAS.sub(replacement, text)
            available = {item["native"] for item in media}
            for match in NATIVE_MEDIA.finditer(translated):
                if match.group(0) not in available:
                    fail(f"{match.group(0)} 没有对应的生效素材槽，请核对引用", "prompt")
            return translated

        events = []
        for event in active_events:
            if event["end"] <= event["start"] or event["end"] > duration:
                fail("事件结束早于开始或超出本镜", "events")
            start, end = event["start"] * 24, event["end"] * 24
            if not float(start).is_integer() or not float(end).is_integer():
                fail("高级事件必须落在24fps帧网格；不偷偷舍入时间", "events")
            events.append(
                {
                    **event,
                    "text": translate(event["text"]),
                    "start_frame": start,
                    "end_frame": end,
                }
            )
        from .director_radar import compiled_local
        try:
            candidate_assets = {row['id']: row for row in candidate_project['assets']}
            candidate_assets.update(assets)
            candidate_project['assets'] = list(candidate_assets.values())
            local = translate(compiled_local(candidate_project, shot))
        except ValueError as error:
            fail(str(error), 'prompt')
            local = translate(shot['simplePrompt'] if shot['writingMode'] == 'simple' else shot['prompt'])
        global_text = translate(doc["global"])
        for token in ALIAS.finditer(doc["global"]):
            if alias_to_id.get(token.group(0)) not in shared:
                fail("全片文字仅可引用全片共享素材", "global")
        if (
            not local.strip()
            and not any(e["text"].strip() for e in events)
            and shot["sound"] != "record"
        ):
            fail("请填写本镜提示词", "prompt")
        board_prompt = "\n".join(prompt_hint(purpose, cell, id_to_native[cell["asset_id"]], assets[cell["asset_id"]])
                                 for purpose, cell in board_cells if cell["asset_id"] in id_to_native)
        prompt = "\n\n".join(
            x
            for x in (
                global_text,
                local,
                board_prompt,
                "\n\n".join(f"[{e['start']}–{e['end']}秒] {e['text']}" for e in events),
            )
            if x
        )
        # Text budget is informative here, not an invented limit of local H3 or vision tokens.
        if len(prompt) > 7000:
            warnings.append(
                {
                    "shot_id": sid,
                    "message": "超过官方提交7000字建议；本地生成无统一硬上限，未截断",
                }
            )
        ratio = doc["ratio"] if doc["sharedRatio"] else shot["ownRatio"]
        source = assets.get(first or last or original_canvas_picture, {})
        if ratio == "原图":
            if not source.get("width") or not source.get("height"):
                fail("原图画幅需要生效图片", "timing")
            fraction = source.get("width", 1) / source.get("height", 1)
        else:
            a, b = map(int, ratio.split(":"))
            fraction = a / b
        sampling = effective_sampling(doc, shot)
        resolution_mp = sampling.get("resolution_mp", generation_settings(doc)["resolution_mp"]) if sampling["mode"] == "single" else sampling["output_mp"]
        two_pass_plan = None
        if sampling["mode"] == "two_pass" or (sampling["mode"] == "hyperflow" and sampling["variant"] in {"upscale8plus4", "upscale4plus4"}):
            from .director_sampling_settings import two_pass_canvas
            two_pass_plan = two_pass_canvas(fraction, resolution_mp)
            width, height = two_pass_plan["width"], two_pass_plan["height"]
            if two_pass_plan["memory_warning"]:
                warnings.append({"shot_id": sid, "message": two_pass_plan["memory_warning"]})
        else:
            width, height = director_canvas(fraction, resolution_mp)
        preprocess = []
        for aid in (first, last):
            if not aid:
                continue
            a = assets.get(aid, {})
            same_ratio = a.get("width", 0) * height == a.get("height", 0) * width
            policy = "disabled" if aid == first else "center"
            preprocess.append(
                {
                    "asset_id": aid,
                    "source": [a.get("width"), a.get("height")],
                    "target": [width, height],
                    "native_crop": policy,
                    "aspect_preserved": True,
                    "padding_needed": not same_ratio,
                    "policy": "contain_letterbox_lanczos_rgb_exif",
                    "state": "planned_not_processed",
                }
            )
            if store and aid in verified_assets and a.get("kind") == "image":
                try:
                    prepared = store.prepare_image(aid, width, height)
                    preprocess[-1].update(state="cpu_processed", actual_input=prepared)
                    for item in media:
                        if item["asset_id"] == aid and item["role"] in {
                            "first_frame",
                            "last_frame",
                        }:
                            item["source_server_path"] = item["server_path"]
                            item["server_path"] = prepared["server_path"]
                            item["sha256"] = prepared["sha256"]
                except (ValueError, OSError) as error:
                    fail(str(error))
        # A lock-source recording is a real audio reference once the
        # conditioning node receives ``add_source_as_reference=True``.  With
        # a first frame that makes the native task Hybrid, not I2VA: I2VA is
        # intentionally fail-closed when any reference media is present.
        source_audio_ref = shot["sound"] == "record" and bool(selected_audio)
        task = (
            "hybrid"
            if (refs or source_audio_ref) and (first or last)
            else "ref2va"
            if (refs or source_audio_ref)
            else "fl2va"
            if first and last
            else "i2va"
            if first
            else "l2va"
            if last
            else "t2va"
        )
        if scope_info:
            # Scope changes only conditioning. Keep the original route's
            # automatic loader / Turbo selection, as well as all explicit picks.
            scope_info["model_route_task"] = (
                "hybrid" if (original_refs or source_audio_ref) and (first or last)
                else "ref2va" if (original_refs or source_audio_ref) else task)
            if scope_info["omitted_prompt_tokens"]:
                warnings.append({"shot_id": sid, "field": SCOPE_FIELD,
                    "message": "本镜不生效的参考标记："
                    + "、".join(scope_info["omitted_prompt_tokens"]) + "。只从实际提交文本移除，原稿未改。"})
        recipe = (
            "avatar_single_segment_progressive_lock_source"
            if shot["sound"] == "record" and first and not last and not refs
            else "native_reference_lock_source"
            if shot["sound"] == "record"
            else "native_ref_voice_stock20"
            if shot["sound"] == "voice"
            else "native_h3"
        )
        controls = []
        if shot.get(CONTROL_FIELD) is not None:
            for stage in _control_stages(doc, shot):
                try:
                    controls.extend(resolve_controls(shot, assets, stage=stage,
                        asset_root=store.input_root if store is not None else None))
                except (ValueError, OSError) as error:
                    fail(f"{stage.upper()}：{error}", CONTROL_FIELD)
        shots.append(
            {
                "id": sid,
                "name": shot["name"],
                "writing_mode": shot["writingMode"],
                "prompt": prompt,
                "source_drafts": {
                    "global": doc["global"],
                    "simple": shot["simplePrompt"],
                    "local": shot["prompt"],
                    "events": deepcopy(shot["events"]),
                },
                "global_prompt": global_text,
                "local_prompt": local,
                **({"reference_board_prompt": board_prompt} if board_prompt else {}),
                "events": events,
                "timeline_start": timeline_start,
                "timeline_end": timeline_start + duration,
                "time": dict(clock),
                "canvas": {
                    "ratio": ratio,
                    "requested_megapixels": resolution_mp,
                    "actual_megapixels": width * height / 1_000_000,
                    "width": width,
                    "height": height,
                    "preprocessing": preprocess,
                },
                "sampling": sampling,
                "two_pass_canvas": two_pass_plan,
                "task_type": task,
                "recipe": recipe,
                "audio_mode": "lock_source" if shot["sound"] == "record" else "native",
                "drive_audio": selected_audio if shot["sound"] == "record" else None,
                "final_audio": selected_audio if shot["sound"] == "record" else None,
                "audio_selection": {
                    "asset_id": selected_audio,
                    "start": shot["start"],
                    "end": shot["end"],
                }
                if selected_audio
                else None,
                "delivery_audio": "original_selected_recording"
                if shot["sound"] == "record"
                else "generated",
                "media_map": media,
                "aliases": [
                    {"alias": token, "asset_id": aid, "native": id_to_native.get(aid)}
                    for token, aid in alias_to_id.items()
                ],
            }
        )
        if literal_slots:
            shots[-1]["literal_slots"] = literal_slots
        if shot.get(cast.FIELD):
            shots[-1]["cast"] = cast.describe(doc, shot, media, sampling)
        if scope_info is not None:
            shots[-1]["reference_scope"] = scope_info
        if first or last:
            shots[-1]["keyframe_endpoints"] = {
                "first_frame_index": clock["delivery_start_frame"] if first else -1,
                "last_frame_index": clock["delivery_end_frame"] - 1 if last else -1}
        if transition_binding is not None:
            shots[-1]["transition_binding"] = transition_binding
        if shot.get(KEYFRAME_FIELD) is not None:
            shots[-1]["middle_keyframes"] = middle
            for item in middle:
                if not item["visible_in_delivery"]:
                    warnings.append({"shot_id": sid, "field": KEYFRAME_FIELD,
                        "message": f"关键帧{item['id']}位于生成帧{item['frame_index']}，不在最终交付范围；保留显式生成时轴选择"})
        if controls:
            shots[-1]["control_regions"] = controls
        if store is not None:
            # Show the actual loader input, not the possibly differently numbered tray.
            # First/last files use the letterboxed SHA, while approval also pins the source bytes.
            rows = []
            timeline_by_role = {(aid, role, keyframe_id): frame for aid, role, keyframe_id, frame in timeline_images}
            for item in media:
                source = assets.get(item["asset_id"], {})
                verified = item["asset_id"] in verified_assets and bool(item.get("server_path"))
                rows.append({**{key: item[key] for key in ("asset_id", "role", "native", "keyframe_id") if key in item},
                             "name": source.get("name"),
                             "frame_index": timeline_by_role.get((item["asset_id"], item["role"], item.get("keyframe_id"))),
                             "source_sha256": source.get("sha256") if verified else None,
                             "input_sha256": item.get("sha256") if verified else None,
                             "path": item.get("server_path") if verified else None,
                             "state": "bytes_verified" if verified else "unavailable"})
            input_binding = {"slots": rows, "prompt": prompt, "audio_selection": shots[-1]["audio_selection"]}
            identity_slots = [{key: row.get(key) for key in ("role", "native", "source_sha256", "input_sha256", "frame_index")}
                              for row in rows]
            selection = shots[-1]["audio_selection"]
            shots[-1]["reference_submission"] = {
                **input_binding, "scope": "compiler_inputs_not_gpu_observation",
                "content_sha256": sha({"slots": identity_slots, "prompt": prompt,
                                       "audio_range": [selection["start"], selection["end"]] if selection else None})
                                  if all(row["state"] == "bytes_verified" for row in rows) else None,
            }
        timeline_start += duration
    report = {
        "schema": "t8.minimax_h3.director_compilation.v1",
        "project_id": project["id"],
        "project_sha256": project_sha256,
        "selection": {"scope": "shot" if shot_id is not None else "project", "shot_id": shot_id},
        "ready": not errors,
        "errors": errors,
        "warnings": warnings,
        "shots": shots,
        "total_seconds": timeline_start,
        "gpu_queued": False,
        "scope": "Project compilation contract; generation is submitted only by the explicit D2 route",
    }
    if any("middle_keyframes" in shot for shot in shots):
        report["extensions"] = {"middle_keyframes": 1}
    if scopes:
        report.setdefault("extensions", {})["reference_scope_v1"] = 1
        report["reference_windows"] = [
            {"shot_id": current_id, "frames": list(span) if span else None}
            for current_id, span in scope_windows.items()
        ]
    if any("cast" in shot for shot in shots):
        report.setdefault("extensions", {})["cast_v1"] = 1
    if any(shot.get("control_regions") for shot in shots):
        report.setdefault("extensions", {})["control_regions_v1"] = True
    report["compilation_sha256"] = sha(report)
    return report
