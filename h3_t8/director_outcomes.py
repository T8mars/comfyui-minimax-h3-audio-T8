"""Pure request-outcome validation, not a queue, tracker or new store."""
from copy import deepcopy
from collections import Counter
from functools import lru_cache
import json
import stat
from threading import Lock

from .director_project import contained, exact_generation_seed, identity, sha


TERMINAL_STATES = frozenset({"success", "error", "cancelled"})


class AmbiguousPrompt(ValueError):
    pass


class _ReceiptIndex:
    """A rebuildable hint, never an authority for media or terminal state."""

    def __init__(self):
        self.lock = Lock()
        self.entries = None


@lru_cache(maxsize=4)
def _index(request_dir):
    return _ReceiptIndex()


def _routing(receipt):
    if not isinstance(receipt, dict):
        return None, None
    result = receipt.get("result")
    report = result.get("report") if isinstance(result, dict) else None
    owner = receipt.get("project_id") or (report.get("project_id") if isinstance(report, dict) else None)
    prompt = receipt.get("prompt_id")
    return (prompt if isinstance(prompt, str) else None,
            owner if isinstance(owner, str) else None)


def _stamp(info):
    # Never reuse a routing hint for a symlink / junction or non-regular file.
    if not stat.S_ISREG(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        return None
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_mode)


def prime_request_index(store):
    """Do cold JSON parsing outside the generation lock. The locked observer
    still enumerates, checks metadata, and re-reads the selected receipts."""
    folder = contained(store.root, "requests")
    if _index(folder).entries is None:
        scan_request_receipts(store, request_ids=())


def scan_request_receipts(store, *, prompt_id=None, project_id=None, request_ids=None):
    """One observation, counting ALL prompt owners before any filtering.

    Cache only routing and stat fields, never drafts or outcomes. Files are
    atomically replaced by Director. Re-enumerate on every call for new/removed
    requests; reparse changes and all selected files. Publish only a complete
    scan. A failed read or enumeration cannot grant a unique owner.
    """
    request_dir = contained(store.root, "requests")
    index = _index(request_dir)
    names = None if request_ids is None else {rid + ".json" for rid in request_ids}
    complete = prompt_id is None and project_id is None and names is None
    with index.lock:
        previous = index.entries or {}
        try:
            paths = sorted(request_dir.iterdir())
        except FileNotFoundError:
            index.entries = {}
            return {}, Counter()
        records, prompts, current = {}, Counter(), {}
        for entry in paths:
            if entry.suffix.lower() != ".json":
                continue
            stamp = _stamp(entry.stat(follow_symlinks=False))
            cached = previous.get(entry.name)
            selected = complete or (names is not None and entry.name in names)
            if stamp is not None and cached is not None and cached[0] == stamp:
                _, prompt, owner = cached
                selected |= prompt_id is not None and prompt_id == prompt
                selected |= project_id is not None and project_id == owner
                if not selected:
                    current[entry.name] = cached
                    if prompt is not None:
                        prompts[prompt] += 1
                    continue
            path = contained(store.root, entry.relative_to(store.root))
            try:
                receipt = json.loads(path.read_text(encoding="utf-8"))
            except (ValueError, TypeError):
                receipt = None
            prompt, owner = _routing(receipt)
            current[entry.name] = (stamp, prompt, owner)
            if prompt is not None:
                prompts[prompt] += 1
            # Preserve malformed entries in the selected snapshot too: absence
            # and corruption have different retry semantics for a batch.
            if (complete or (names is not None and path.name in names)
                    or (prompt_id is not None and prompt == prompt_id)
                    or (project_id is not None and owner == project_id)):
                records[path] = receipt
        index.entries = current
        return records, prompts


def require_unique_prompt(prompts, prompt_id):
    if prompts.get(prompt_id, 0) != 1:
        raise AmbiguousPrompt("任务 ID 对应的生成回执不唯一；没有猜测归属、写入终态或自动重试。")


def terminal_payload(observed):
    if not isinstance(observed, dict):
        return None
    state = observed.get("state")
    outputs = observed.get("outputs", {})
    if not isinstance(state, str) or state not in TERMINAL_STATES or not isinstance(outputs, dict):
        return None
    payload = {"state": state, "outputs": deepcopy(outputs)}
    if isinstance(observed.get("status"), dict):
        payload["status"] = deepcopy(observed["status"])
    from .director_stage_reuse import reuse_reports
    reports = reuse_reports(outputs)
    if reports:
        payload["stage_reuse"] = reports
    return payload


def receipt_owner(receipt):
    """Validate known bindings; legacy receipts need no invented snapshot."""
    result = receipt.get("result")
    result = {} if result is None else result
    if not isinstance(result, dict):
        raise ValueError("生成回执结果形状损坏")
    if result.get("prompt_id") is not None and result["prompt_id"] != receipt.get("prompt_id"):
        raise ValueError("生成回执任务身份不一致")
    report = result.get("report")
    report = {} if report is None else report
    if not isinstance(report, dict):
        raise ValueError("生成回执报告形状损坏")
    selection = report.get("selection")
    selection = {} if selection is None else selection
    if not isinstance(selection, dict):
        raise ValueError("生成回执镜头归属损坏")
    owners = [identity(value) for value in (receipt.get("project_id"), report.get("project_id")) if value is not None]
    shots = [identity(value) for value in (receipt.get("shot_id"), selection.get("shot_id")) if value is not None]
    if not owners or not shots or len(set(owners)) != 1 or len(set(shots)) != 1:
        raise ValueError("生成回执项目或镜头归属不一致")
    owner, shot = owners[0], shots[0]
    snapshot = receipt.get("snapshot")
    if snapshot is not None or receipt.get("snapshot_sha256") is not None:
        if not isinstance(snapshot, dict) or sha(snapshot) != receipt.get("snapshot_sha256"):
            raise ValueError("生成回执配置快照校验失败")
        project = snapshot.get("project")
        if (not isinstance(project, dict) or project.get("id") != owner or snapshot.get("shot_id") != shot):
            raise ValueError("生成回执配置快照归属不一致")
        if snapshot.get("seed") is not None and result.get("seed") is not None:
            if exact_generation_seed(snapshot["seed"]) != exact_generation_seed(result["seed"]):
                raise ValueError("生成回执种子与配置快照不一致")
    return owner, shot
