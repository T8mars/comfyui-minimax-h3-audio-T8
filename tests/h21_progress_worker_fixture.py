"""Portable tiny-test worker fixtures; no service, model files or GPU.

The router is the original stdlib-only owned-thread observation fixture,
relocated from the frozen research tree. It never replaces Core functions or
claims trained-model consumption. The actual whole Core main/worker is loaded
from folder_paths, not a machine-specific or development-artifact path.
"""
import importlib.util
import logging
from pathlib import Path
import sys
from fixtures.h21_observers.worker_router import OwnedWorkerRouter as OwnedWorkerRouter

import folder_paths
from comfy.cli_args import args


def actual_main(tmp_path):
    args.disable_all_custom_nodes = True
    args.whitelist_custom_nodes = []
    args.cache_none = True
    args.enable_agent = args.enable_manager = False
    for label in ("input", "output", "temp", "user"):
        path = tmp_path / label
        path.mkdir(exist_ok=True)
        setattr(args, label + "_directory", str(path))
        getattr(folder_paths, "set_" + label + "_directory")(str(path))
    path = Path(folder_paths.__file__).parent / "main.py"
    old_argv = sys.argv
    old_streams = sys.stdout, sys.stderr
    root_logger = logging.getLogger()
    old_level, old_handlers = root_logger.level, tuple(root_logger.handlers)
    sys.argv = [str(path)]
    try:
        spec = importlib.util.spec_from_file_location("_portable_actual_Core_main_worker", path)
        result = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = result
        spec.loader.exec_module(result)
        return result
    finally:
        sys.argv = old_argv
        # Core main imports its real logger setup. Preserve the test process's
        # incoming capture/level rather than leaking INFO into later tests or
        # weakening their no-warning assertions to compensate for this fixture.
        sys.stdout, sys.stderr = old_streams
        root_logger.setLevel(old_level)
        for handler in tuple(root_logger.handlers):
            if handler not in old_handlers:
                root_logger.removeHandler(handler)
                handler.close()


class CapturedServer:
    def __init__(self):
        self.client_id = self.last_node_id = self.last_prompt_id = None
        self.workflow_metadata, self.sockets_metadata, self.events = {}, {}, []

    def send_sync(self, event, data, sid=None):
        self.events.append((event, data, sid))


class FiniteQueue:
    def __init__(self, jobs):
        self.jobs, self.history = list(jobs), []

    def get(self, timeout):
        if not self.jobs:
            raise SystemExit(0)
        return self.jobs.pop(0)

    def task_done(self, item_id, history, *, status, process_item):
        self.history.append(dict(item_id=item_id, result=history, status=status))

    def get_tasks_remaining(self):
        return len(self.jobs)

    def get_flags(self):
        return {}
