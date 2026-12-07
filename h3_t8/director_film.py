"""Frozen, adopted-version film playlists. CPU media only; never queue a model.

Source outputs are not changed. A content-addressed copy makes a review playlist
stable even when a Core output with the same filename is later replaced.
"""
from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import shutil
import threading
import uuid

from .director_project import atomic_json, contained, file_sha, identity, sha, validate_project


SCHEMA = 't8.director.film.v1'
MAX_BYTES = 20 * 1024**3
_LOCK = threading.RLock()
EXTENSIONS = {'.mp4', '.mov', '.mkv', '.webm'}


def output_videos(record):
    result = []
    outputs = record.get('outputs') or {}
    if not isinstance(outputs, dict):
        return result
    for output in outputs.values():
        if not isinstance(output, dict):
            continue
        for key in ('videos', 'gifs', 'video', 'images'):
            rows = output.get(key) or []
            if not isinstance(rows, list):
                continue
            for item in rows:
                if isinstance(item, dict) and Path(str(item.get('filename', ''))).suffix.lower() in EXTENSIONS:
                    result.append(item)
    return result


def result_key(record):
    if record.get('external_take_id'):
        return 'external:' + identity(record['external_take_id'])
    if record.get('prompt_id'):
        return record['prompt_id']
    videos = output_videos(record)
    if not videos:
        return None
    media = videos[0]
    return 'legacy:' + json.dumps([record['shot_id'], media.get('type') or 'output',
                                   (media.get('subfolder') or '').replace('\\', '/'), media['filename']],
                                  ensure_ascii=False, separators=(',', ':'))


def inspect_media(path):
    """Fully decode video/audio; report measured media, not requested shot timing."""
    from .director_media import inspect_media as inspect_isolated

    return inspect_isolated(path)


def _copy_media(store, source):
    digest = file_sha(source)
    suffix = source.suffix.lower()
    cache = contained(store.root, f'film_media/{digest}{suffix}')
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        if file_sha(cache) != digest:
            raise ValueError('已冻结的媒体副本校验失败；保留损坏证据，没有覆盖或换片')
    else:
        if shutil.disk_usage(cache.parent).free < source.stat().st_size + 64 * 1024**2:
            raise ValueError('磁盘空间不足以保存稳定成片副本')
        temporary = cache.with_name(cache.name + '.' + uuid.uuid4().hex + '.tmp')
        try:
            shutil.copyfile(source, temporary)
            if file_sha(temporary) != digest or file_sha(source) != digest:
                raise ValueError('成片在核对期间发生变化，请重新准备')
            temporary.replace(cache)
        finally:
            temporary.unlink(missing_ok=True)
    return cache, digest


def prepare_film(store, project, records, output_root):
    project = validate_project(project)
    owner = identity(project['id'])
    output_root = Path(output_root).resolve()
    entries, errors, sources, total_bytes = [], [], [], 0
    for index, shot in enumerate(project['doc']['shots']):
        entry = {'shot_id': shot['id'], 'shot_number': index + 1, 'name': shot['name'],
                 'version_id': shot.get('adoptedResultId')}
        try:
            if not entry['version_id']:
                raise ValueError('尚未采用成片版本；请先为此镜选择并采用一版')
            matches = [record for record in records if record.get('shot_id') == shot['id'] and result_key(record) == entry['version_id']]
            from .director_stage_reuse import is_low_preview
            if (len(matches) != 1 or matches[0].get('state') != 'success'
                    or is_low_preview(matches[0].get('recipe'))):
                raise ValueError('采用版本缺失或未成功，不会自动改用最新版')
            videos = output_videos(matches[0])
            if len(videos) != 1:
                raise ValueError('采用版本必须包含唯一成片，不能猜测多个输出中的哪一条')
            media = videos[0]
            if (media.get('type') or 'output') != 'output':
                raise ValueError('仅支持 Core output 中的持久成片')
            filename = media['filename']
            if Path(filename).name != filename or '/' in filename or '\\' in filename:
                raise ValueError('成片文件名必须是单一文件名')
            source = contained(output_root, str(Path((media.get('subfolder') or '').replace('\\', '/')) / filename))
            if not source.is_file():
                raise ValueError('采用版本的文件已缺失')
            total_bytes += source.stat().st_size
            if total_bytes > MAX_BYTES:
                raise ValueError('一次整片准备最多 20 GiB，请分批整理')
            sources.append((entry, shot, source))
        except (OSError, ValueError, TypeError) as error:
            errors.append({**entry, 'message': str(error)})
    if errors:
        return {'ready': False, 'errors': errors, 'entries': [], 'project_id': owner}
    with _LOCK:
        for entry, shot, source in sources:
            try:
                cache, digest = _copy_media(store, source)
                record = next(row for row in records if row.get('shot_id') == entry['shot_id'] and result_key(row) == entry['version_id'])
                external = record.get('origin') == 'external'
                if external and digest != record.get('media_sha256'):
                    raise ValueError('外片在固定副本前字节改变，拒绝更换已登记版本')
                evidence = inspect_media(cache)
                trim = shot.get('filmTrim') or {}
                start, end = trim.get('in_frame', 0), trim.get('out_frame', evidence['frames'])
                if type(start) is not int or type(end) is not int or not 0 <= start < end <= evidence['frames']:
                    raise ValueError('整片采用范围必须是成片内有效整数帧，结束帧不包含在范围中')
                entries.append({**entry, 'media_sha256': digest, 'media_file': cache.relative_to(store.root).as_posix(),
                                'source_file': source.relative_to(output_root).as_posix(), 'bytes': cache.stat().st_size,
                                'media': evidence, 'in_frame': start, 'out_frame': end,
                                'seconds': (end-start)/evidence['fps']})
                if external:
                    from copy import deepcopy
                    entries[-1].update(origin='external', can_resample=False,
                        decoded_clock=deepcopy(record['decoded_clock']), source_timing=deepcopy(record['source_timing']),
                        provenance_category=record['provenance_category'])
            except (OSError, ValueError, TypeError) as error:
                errors.append({**entry, 'message': '无法准备此镜：' + str(error)})
        if errors:
            return {'ready': False, 'errors': errors, 'entries': [], 'project_id': owner}
        manifest = {'schema': SCHEMA, 'id': str(uuid.uuid4()), 'project_id': owner,
                    'project_sha256': sha(project), 'title': project['title'], 'entries': entries,
                    'duration': sum(entry['seconds'] for entry in entries), 'ready': True}
        manifest['sha256'] = sha(manifest)
        atomic_json(contained(store.root, f"films/{manifest['id']}.json"), manifest)
        return manifest


def load_film(store, project_id, film_id):
    path = contained(store.root, f'films/{identity(film_id)}.json')
    manifest = json.loads(path.read_text(encoding='utf-8'))
    payload = {key: value for key, value in manifest.items() if key != 'sha256'}
    if (manifest.get('schema') != SCHEMA or manifest.get('id') != film_id
            or manifest.get('project_id') != identity(project_id) or sha(payload) != manifest.get('sha256')):
        raise ValueError('整片清单身份或校验失败')
    return manifest


def _repair_time(value):
    if not isinstance(value, dict) or set(value) != {"num", "den"}:
        raise ValueError("返修区间须提交精确时间分数")
    n, d = value["num"], value["den"]
    if type(n) is not int or type(d) is not int or not 0 <= n <= 2**53-1 or not 1 <= d <= 2**31:
        raise ValueError("返修时间分数超出范围")
    return Fraction(n, d)


def _time_wire(value):
    return {"num": value.numerator, "den": value.denominator}


def map_repair_range(film, start_wire, end_wire):
    """Split [start,end) at cuts and pin the exact adopted source frames."""
    start, end = _repair_time(start_wire), _repair_time(end_wire)
    if end <= start:
        raise ValueError("返修区间的结束时间必须晚于开始")
    cursor, spans = Fraction(0), []
    for entry in film["entries"]:
        fps = Fraction(str(entry["media"]["fps"])).limit_denominator(100_000)
        left, right = entry["in_frame"], entry["out_frame"]
        if fps <= 0 or not 0 <= left < right:
            raise ValueError("冻结镜头的帧率或范围无效")
        cut = cursor + (right-left)/fps
        lower, upper = max(start, cursor), min(end, cut)
        if lower < upper:
            first = left + (lower-cursor)*fps
            last = left + (upper-cursor)*fps
            spans.append({"shot_id": entry["shot_id"], "shot_number": entry["shot_number"],
                          "version_id": entry["version_id"], "media_sha256": entry["media_sha256"],
                          "in_frame": first.numerator // first.denominator,
                          "out_frame": -(-last.numerator // last.denominator),
                          "fps": _time_wire(fps), "film_start": _time_wire(lower), "film_end": _time_wire(upper)})
        cursor = cut
    if end > cursor or not spans:
        raise ValueError("返修区间超出冻结整片；没有自动截短")
    return spans


def make_repair_note(film, *, text, start, end):
    if not isinstance(text, str) or not text.strip() or len(text) > 10_000:
        raise ValueError("请填写1–10000字的返修说明")
    start, end = _time_wire(_repair_time(start)), _time_wire(_repair_time(end))
    note = {"schema": "t8.director.repair_note.v1", "project_id": film["project_id"],
            "film_id": film["id"], "film_sha256": film["sha256"],
            "start": start, "end": end, "text": text,
            "spans": map_repair_range(film, start, end)}
    return {**note, "sha256": sha(note)}


def repair_mark_time(film, mark):
    if not isinstance(mark, dict) or set(mark) != {"index", "frame"}:
        raise ValueError("返修标记必须包含镜头序号和源帧")
    index, frame = mark["index"], mark["frame"]
    entries = film["entries"]
    if type(index) is not int or type(frame) is not int or not 0 <= index < len(entries):
        raise ValueError("返修标记的镜头序号或源帧无效")
    target = entries[index]
    if not target["in_frame"] <= frame <= target["out_frame"]:
        raise ValueError("返修标记不在采用的源帧区间")
    def fps(entry):
        return Fraction(str(entry["media"]["fps"])).limit_denominator(100_000)
    elapsed = sum(((entry["out_frame"]-entry["in_frame"])/fps(entry) for entry in entries[:index]), Fraction(0))
    return _time_wire(elapsed+(frame-target["in_frame"])/fps(target))


def save_repair_note(store, project_id, film_id, body):
    film = load_film(store, project_id, film_id)
    if body["film_sha256"] != film["sha256"]:
        raise ValueError("原整片清单已变化；没有写入返修单")
    note = make_repair_note(film, text=body["text"], start=repair_mark_time(film, body["start"]),
                            end=repair_mark_time(film, body["end"]))
    with _LOCK:
        for span in note["spans"]:
            film_media(store, project_id, film_id, span["shot_number"]-1)
        atomic_json(contained(store.root, f"film_repairs/{project_id}/{note['sha256']}.json"), note)
    return note


def read_repair_notes(store, project_id, film_id):
    film = load_film(store, project_id, film_id)
    folder = contained(store.root, f"film_repairs/{project_id}")
    result = []
    for path in sorted(folder.glob("*.json")):
        note = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(note, dict) or note.get("project_id") != project_id
                or note.get("schema") != "t8.director.repair_note.v1"
                or path.stem != note.get("sha256")
                or sha({k:v for k,v in note.items() if k != "sha256"}) != note["sha256"]):
            raise ValueError("返修单内容或归属校验失败；没有把旧记录重新签名")
        try:
            current = map_repair_range(film, note["start"], note["end"])
            state = "current" if current == note["spans"] else "stale"
        except ValueError:
            state = "stale"
        result.append({**note, "state": state})
    return {"film_sha256": film["sha256"], "notes": result}


def film_media(store, project_id, film_id, index):
    manifest = load_film(store, project_id, film_id)
    if type(index) is not int or not 0 <= index < len(manifest['entries']):
        raise ValueError('整片镜头序号无效')
    entry = manifest['entries'][index]
    path = contained(store.root, entry['media_file'])
    if not path.is_file() or file_sha(path) != entry['media_sha256']:
        raise ValueError('冻结成片副本已缺失或变化，拒绝替换播放')
    return path
