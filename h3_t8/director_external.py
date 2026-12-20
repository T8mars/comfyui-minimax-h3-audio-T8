"""immutable external takes, no queue or StageResult."""
from __future__ import annotations

from copy import deepcopy
import json
import math
import os
from pathlib import Path
import re
import shutil
import threading
import time
import uuid

from .director_project import (
    ProjectConflict, _LOCK as PROJECT_LOCK, atomic_json, contained,
    canonical, file_sha, identity, sha,
)

SCHEMA = 't8.director.external_take.v1'
PROVENANCE = {'external', 'local_mux', 'upscaled', 'repaired'}
EXTENSIONS = {'.mp4', '.mov', '.mkv', '.webm'}
MAX_BYTES = 1024**3
_MAX_RECEIPT_BYTES = 65536
_TAKE_LOCKS = tuple(threading.RLock() for _ in range(64))


def _take_lock(take_id):
    return _TAKE_LOCKS[uuid.UUID(identity(take_id)).int % len(_TAKE_LOCKS)]


def _artifact_path(root, project_id, take_id):
    return contained(Path(root), f"T8_Director_External/{identity(project_id)}/{identity(take_id)}.frame-map.jsonl")


def _withdrawal_path(store, project_id, take_id):
    return contained(store.root, f"external_take_withdrawals/{identity(project_id)}/{identity(take_id)}.json")


def _withdrawn(store, receipt):
    path = _withdrawal_path(store, receipt["project_id"], receipt["take_id"])
    if not path.exists():
        return False
    desired = {"schema": "t8.director.external_take.withdrawal.v1", "take_sha256": receipt["sha256"]}
    if json.loads(path.read_text(encoding="utf-8")) != desired:
        raise ValueError("外片撤回记录与登记回执不匹配。")
    return True


def conversion_preview(store, project_id, asset_id, video_index=None):
    project_id, asset_id = identity(project_id), identity(asset_id)
    if not any(row["id"] == asset_id for row in store.load(project_id)["assets"]):
        raise ValueError("先保存工程；转换素材须属于此工程。")
    asset = store.asset(asset_id, verify=True)
    if asset["kind"] != "video":
        raise ValueError("先上传实拍视频。")
    from .director_external_convert import preview
    return preview(contained(store.input_root, asset["server_path"]), asset["sha256"], video_index)


def conversion_reference(store, project_id, asset_id, settings):
    """Produce an explicit, reusable input, not a take, queue item or adoption."""
    import tempfile
    from .director_external_convert import convert, options

    project_id, asset_id = identity(project_id), identity(asset_id)
    settings = options(settings)
    asset = store.asset(asset_id, verify=True)
    if asset["kind"] != "video" or asset["sha256"] != settings["source_sha256"]:
        raise ValueError("参考副本与原片预览不一致，请重新预览。")
    source = contained(store.input_root, asset["server_path"])
    key = {"version": "t8-reference-v1", "project_id": project_id,
           "asset_id": asset_id, "conversion": settings}
    aid = str(uuid.uuid5(uuid.NAMESPACE_URL, sha(key)))
    root = contained(store.input_root, "t8_director")
    root.mkdir(exist_ok=True, parents=True)
    destination = contained(root, aid)
    def still_bound():
        project = store.load(project_id)
        if not any(a["id"] == asset_id and a.get("sha256") == asset["sha256"]
                   for a in project["assets"]):
            raise ProjectConflict("参考原片不再属于该已保存项目。")

    with _take_lock(aid):
        still_bound()
        if destination.exists():
            info = json.loads((destination / "selection.json").read_text(encoding="utf-8"))
            previous = store.asset(aid, verify=True)
            if (info.get("request") != key or previous["sha256"] != info.get("output_sha256")
                    or file_sha(destination / "frame-map.jsonl") != info.get("map_sha256")):
                raise ValueError("参考副本绑定或帧映射不一致，未覆盖。")
            return previous
        with tempfile.TemporaryDirectory(dir=root, prefix=".reference-") as temp:
            stage = Path(temp)
            receipt, evidence = convert(source, stage/"source.mp4", stage/"frame-map.jsonl", settings)
            if (stage/"source.mp4").stat().st_size > MAX_BYTES:
                raise ValueError("参考副本超过导演台单个上传文件限制。")
            if evidence["media"]["audio_channels"] > 2:
                raise ValueError("H3 参考伴音最多使用双声道，请选立体声下混或不带音轨。原片不变。")
            atomic_json(stage/"selection.json", {"request": key,
                "output_sha256": receipt["converted_sha256"], "map_sha256": receipt["map_sha256"],
                "stream": receipt["source"]["video_stream"], "audio_policy": receipt["audio_policy"]})
            name = f"参考 · 画轨 {receipt['source']['video_stream']} · "
            name += ("静音" if settings["audio_index"] is None else
                     f"音轨 {settings['audio_index']}" + (" 下混" if settings.get("mix_stereo") else ""))
            with PROJECT_LOCK:
                still_bound()
                if file_sha(source) != asset["sha256"]:
                    raise ValueError("原片已改变，请重新预览。")
                # Move the complete set together. The temporary directory is
                # still owned by the context manager if registration fails.
                ready = stage/"ready"
                ready.mkdir()
                for f in ("source.mp4", "frame-map.jsonl", "selection.json"):
                    (stage/f).rename(ready/f)
                ready.rename(destination)
                try:
                    return store.register_asset(destination/"source.mp4", aid, name+" · "+asset["name"])
                except Exception:
                    destination.rename(ready)
                    raise


def browser_project_sha(project):
    """Scope JSON Number equivalence to incoming external-take snapshots.

    Browsers serialize Python's 5.0 as 5. Normalize only safe integral floats,
    keeping booleans, large integers, all keys/content and array order distinct.
    The general canonical function and existing persisted receipts are not
    rewritten. This stable request hash also preserves exact UUID retries
    after the project has subsequently been edited.
    """
    def numbers(value):
        if (type(value) is float and abs(value) <= 2**53 - 1
                and math.isfinite(value) and value.is_integer()):
            return int(value)
        if isinstance(value, dict):
            return {key: numbers(item) for key, item in value.items()}
        if isinstance(value, list):
            return [numbers(item) for item in value]
        return value

    return sha(numbers(project))


def _request(value):
    fields = {'project_id', 'shot_id', 'asset_id', 'take_id', 'expected_revision',
              'project_sha256', 'label', 'provenance_category'}
    if not isinstance(value, dict) or set(value) not in (fields, fields | {"conversion"}):
        raise ValueError('外部take请求字段不完整或包含未知生成参数')
    result = deepcopy(value)
    if "conversion" in result:
        from .director_external_convert import options
        result["conversion"] = options(result["conversion"])
    for key in ('project_id', 'shot_id', 'asset_id', 'take_id'):
        result[key] = identity(result[key])
    if type(result['expected_revision']) is not int or result['expected_revision'] < 1:
        raise ValueError('请先保存项目后登记外部take')
    if not isinstance(result['project_sha256'], str) or not re.fullmatch('[0-9a-f]{64}', result['project_sha256']):
        raise ValueError('外部take缺少完整项目SHA')
    label = result['label']
    if not isinstance(label, str) or not label.strip() or len(label) > 200 or any(ord(char) < 32 for char in label):
        raise ValueError('take名称须为1–200字符单行文字')
    if result['provenance_category'] not in PROVENANCE:
        raise ValueError('外部take来源类别无效')
    return result


def _receipt_path(store, project_id, take_id):
    return contained(store.root, f'external_takes/{identity(project_id)}/{identity(take_id)}.json')


def _read_receipt(path, project_id, take_id):
    if path.stat().st_size > _MAX_RECEIPT_BYTES:
        raise ValueError('外部take回执超过64KiB')
    value = json.loads(path.read_text(encoding='utf8'))
    if not isinstance(value, dict):
        raise ValueError('外部take回执不是对象')
    claimed = value.get('sha256')
    body = {key: item for key, item in value.items() if key != 'sha256'}
    if (body.get('schema') != SCHEMA or body.get('project_id') != identity(project_id)
            or body.get('take_id') != identity(take_id) or sha(body) != claimed
            or body.get('request_fingerprint') != sha(body.get('request'))):
        raise ValueError('外部take回执身份或完整性不符')
    request = _request(body['request'])
    if any(request[key] != body[key] for key in ('project_id', 'shot_id', 'asset_id', 'take_id')):
        raise ValueError('外部take回执归属矛盾')
    if (body.get('origin') != 'external' or body.get('can_resample') is not False
            or body.get('snapshot_available') is not False):
        raise ValueError('外部take不能声明为生成快照或可精确重采样')
    expected = f'T8_Director_External/{project_id}/{take_id}{body["extension"]}'
    if body.get('output_file') != expected or body['extension'] not in EXTENSIONS:
        raise ValueError('外部take输出路径不符')
    from .director_media import _result
    _result('external', {key: body[key] for key in ('media', 'source_timing', 'decoded_clock')})
    conversion = body.get("conversion")
    if (conversion is None) != ("conversion" not in request):
        raise ValueError("转换申请与固定回执缺少绑定。")
    if conversion is not None:
        from .director_external_convert import SCHEMA as conversion_schema, _preview_data
        if (not isinstance(conversion, dict) or conversion.get("schema") != conversion_schema
                or conversion.get("settings") != request["conversion"]
                or conversion.get("source_sha256") != request["conversion"]["source_sha256"]
                or not isinstance(conversion.get("source"), dict)
                or sha(_preview_data(conversion["source"], conversion["source_sha256"])) != request["conversion"]["preview_sha256"]
                or conversion.get("converted_sha256") != body["media_sha256"]
                or not isinstance(conversion.get("map_sha256"), str)
                or not re.fullmatch("[0-9a-f]{64}", conversion["map_sha256"])):
            raise ValueError("转换件的来源、映射或成片身份不符。")
    return value


def _record(receipt, output_root):
    source = contained(Path(output_root), receipt['output_file'])
    if source.stat().st_size != receipt['size'] or file_sha(source) != receipt['media_sha256']:
        raise ValueError('外部take成片已缺失或字节改变，不替换其它版本')
    conversion = receipt.get("conversion")
    if conversion is not None:
        mapping = _artifact_path(output_root, receipt["project_id"], receipt["take_id"])
        if not mapping.is_file() or file_sha(mapping) != conversion["map_sha256"]:
            raise ValueError("转换件的时间映射已丢失或改变。")
    return {'shot_id': receipt['shot_id'], 'prompt_id': None,
            'external_take_id': receipt['take_id'], 'origin': 'external',
            'can_resample': False, 'snapshot_available': False,
            'request_id': None, 'seed': None, 'state': 'success',
            'outputs': {'external': {'images': [{'filename': source.name,
                'subfolder': str(Path(receipt['output_file']).parent).replace('\\', '/'), 'type': 'output'}]}},
            'recipe': '外部take · ' + receipt['request']['label'],
            'submitted_at': receipt['registered_at'], 'shot_rev': receipt['shot_rev'],
            'media_sha256': receipt['media_sha256'], 'media': deepcopy(receipt['media']),
            'source_timing': deepcopy(receipt['source_timing']),
            'decoded_clock': deepcopy(receipt['decoded_clock']),
            'provenance_category': receipt['request']['provenance_category'],
            'provenance_is_user_label_not_generation_proof': True,
            'source_asset_id': receipt['asset_id'], 'receipt_sha256': receipt['sha256'],
            **({'conversion': deepcopy(conversion)} if conversion is not None else {})}


def register_external_take(store, value, output_root):
    """Append one explicit saved-project take; never edit/adopt the project."""
    request = _request(value)
    project_id, shot_id, asset_id, take_id = (request[key] for key in ('project_id', 'shot_id', 'asset_id', 'take_id'))
    output_root = Path(output_root).resolve()
    receipt_path = _receipt_path(store, project_id, take_id)

    def saved_project():
        project = store.load(project_id)
        if (project['revision'] != request['expected_revision']
                or request['project_sha256'] not in (sha(project), browser_project_sha(project))):
            raise ProjectConflict('项目版本或内容已变化；保留草稿，请重新保存并登记take')
        shot = next((item for item in project['doc']['shots'] if item['id'] == shot_id), None)
        if shot is None:
            raise ValueError('外部take镜头不属于当前已保存项目')
        if not any(item['id'] == asset_id for item in project['assets']):
            raise ValueError('外部take素材不属于当前已保存项目')
        return project, shot

    settings = request.get("conversion")
    with _take_lock(take_id):
        if receipt_path.exists():
            receipt = _read_receipt(receipt_path, project_id, take_id)
            if receipt['request_fingerprint'] != sha(request):
                raise ValueError('同一个take UUID已对应不同内容，拒绝覆盖')
            return {'record': _record(receipt, output_root), 'already_registered': True,
                    **({'withdrawn': True} if _withdrawn(store, receipt) else {})}
        _, shot = saved_project()
        asset = store.asset(asset_id, verify=True)
        if asset['kind'] != 'video':
            raise ValueError('外部take必须选中已上传的视频素材')
        source = contained(store.input_root, asset['server_path'])
        suffix = source.suffix.lower()
        if suffix not in EXTENSIONS or not 0 < asset['size'] <= MAX_BYTES:
            raise ValueError('外部take须为支持格式、最多1GiB的视频')
        if settings is not None:
            if settings['source_sha256'] != asset['sha256']:
                raise ValueError('已选择素材和预览原片身份不符。')
            suffix = '.mp4'
        relative = f'T8_Director_External/{project_id}/{take_id}{suffix}'
        target = contained(output_root, relative)
        map_path = _artifact_path(output_root, project_id, take_id)
        if not registration_absent(store, project_id, take_id, output_root):
            raise ValueError('外部take输出已存在但无匹配回执，拒绝覆盖；请保留证据')
        target.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(target.parent).free < asset['size'] + 64 * 1024**2:
            raise ValueError('空间不足以保存不可变外部take副本')
        token = uuid.uuid4().hex
        temporary = target.with_name(take_id + '.' + token + ('.mp4' if settings is not None else '.tmp'))
        temp_map = target.with_name(take_id + '.' + token + '.jsonl')
        try:
            conversion = None
            if settings is None:
                shutil.copyfile(source, temporary)
                if file_sha(temporary) != asset['sha256'] or file_sha(source) != asset['sha256']:
                    raise ValueError('外部take素材在复制时改变，未登记')
                # Explicit exact-clock operation; no header-only approval fallback.
                from .director_media import run_media
                evidence = run_media('external', temporary.resolve())
                if file_sha(temporary) != asset['sha256'] or file_sha(source) != asset['sha256']:
                    raise ValueError('外部take素材在解码时改变，未登记')
                media_hash, size = asset['sha256'], asset['size']
            else:
                from .director_external_convert import convert
                conversion, evidence = convert(source, temporary, temp_map, settings)
                media_hash, size = conversion['converted_sha256'], temporary.stat().st_size
            receipt = {'schema': SCHEMA, 'project_id': project_id, 'shot_id': shot_id,
                       'asset_id': asset_id, 'take_id': take_id, 'extension': suffix,
                       'request': request, 'request_fingerprint': sha(request),
                       'registered_at': time.time(), 'shot_rev': shot['rev'],
                       'origin': 'external', 'can_resample': False, 'snapshot_available': False,
                       'media_sha256': media_hash, 'size': size, 'output_file': relative,
                       'media': evidence['media'], 'source_timing': evidence['source_timing'],
                       'decoded_clock': evidence['decoded_clock']}
            if conversion is not None:
                receipt['conversion'] = conversion
            receipt['sha256'] = sha(receipt)
            if len(canonical(receipt).encode('utf8')) > _MAX_RECEIPT_BYTES:
                raise ValueError('外部take回执超过64KiB，未登记；请精简音轨元数据。')
            # Use the existing project CAS lock for the final check+commit;
            # don't hold it while decoding or mutate the project revision.
            with PROJECT_LOCK:
                saved_project()
                store.asset(asset_id, verify=True)
                if not registration_absent(store, project_id, take_id, output_root):
                    raise ValueError('外部take目标已占用，拒绝覆盖')
                outputs = [(temporary, target)]
                if conversion is not None:
                    outputs.append((temp_map, map_path))
                published = []
                try:
                    for scratch, destination in outputs:
                        # No-clobber on both platforms, including Windows
                        # volumes without hard links. Roll back only our files.
                        original = scratch.stat()
                        if os.name == 'nt':
                            scratch.rename(destination)
                        else:
                            os.link(scratch, destination)
                        published.append((destination, original))
                    atomic_json(receipt_path, receipt)
                except BaseException:
                    if not receipt_path.exists():
                        for path, original in reversed(published):
                            if path.exists() and os.path.samestat(path.stat(), original):
                                path.unlink()
                    raise
            return {'record': _record(receipt, output_root), 'already_registered': False}
        finally:
            temporary.unlink(missing_ok=True)
            temp_map.unlink(missing_ok=True)


def withdraw_conversion(store, project_id, take_id, expected_receipt):
    # Withdraw the non-adopted derived version without deleting bytes.
    project_id, take_id = identity(project_id), identity(take_id)
    with _take_lock(take_id), PROJECT_LOCK:
        receipt = _read_receipt(_receipt_path(store, project_id, take_id), project_id, take_id)
        if not receipt.get('conversion') or receipt['sha256'] != expected_receipt:
            raise ValueError('只能撤回当前已核对的衍生转换件。')
        project = store.load(project_id)
        if any(s.get('adoptedResultId') == 'external:' + take_id for s in project['doc']['shots']):
            raise ValueError('该件已被采用，请先更换镜头采用版本。')
        path = _withdrawal_path(store, project_id, take_id)
        if not _withdrawn(store, receipt):
            atomic_json(path, {"schema": "t8.director.external_take.withdrawal.v1", "take_sha256": receipt["sha256"]})
        return {'take_id': take_id, 'withdrawn': True, 'files_deleted': False}


def conversion_map_file(store, project_id, take_id, output_root):
    receipt = _read_receipt(_receipt_path(store, project_id, take_id), project_id, take_id)
    if not receipt.get('conversion'):
        raise ValueError('原字节登记没有转换时间映射。')
    mapping = _artifact_path(output_root, project_id, take_id)
    if file_sha(mapping) != receipt['conversion']['map_sha256']:
        raise ValueError('转换时间映射不再匹配已保存回执。')
    return mapping


def external_results(store, project_id, output_root):
    """Never substitute an old/local asset for a damaged frozen take."""
    project_id = identity(project_id)
    if output_root is None:
        return []
    records = []
    folder = contained(store.root, f'external_takes/{project_id}')
    for path in sorted(folder.glob('*.json')):
        take_id = None
        receipt = None
        try:
            take_id = identity(path.stem)
            path = contained(store.root, path.relative_to(store.root))
            receipt = _read_receipt(path, project_id, take_id)
            if not _withdrawn(store, receipt):
                records.append(_record(receipt, output_root))
        except (OSError, ValueError, TypeError, KeyError):
            # A corrupt receipt has no trustworthy shot owner; report a
            # project-level diagnostic, never invent a playable take.
            records.append({'shot_id': receipt['shot_id'] if receipt else None,
                'prompt_id': None, 'external_take_id': take_id,
                'origin': 'external', 'can_resample': False, 'snapshot_available': False,
                'state': 'error', 'outputs': {}, 'submitted_at': 0,
                'integrity_error': '外部take回执或固定成片已缺失/改变，未替换其它版本'})
    return records


def registration_absent(store, project_id, take_id, output_root):
    """Proof at response time only; a partial/orphan output stays ambiguous."""
    project_id, take_id = identity(project_id), identity(take_id)
    with _take_lock(take_id):
        if (_receipt_path(store, project_id, take_id).exists()
                or _withdrawal_path(store, project_id, take_id).exists()
                or _artifact_path(output_root, project_id, take_id).exists()):
            return False
        return not any(contained(Path(output_root),
            f'T8_Director_External/{project_id}/{take_id}{suffix}').exists() for suffix in EXTENSIONS)
