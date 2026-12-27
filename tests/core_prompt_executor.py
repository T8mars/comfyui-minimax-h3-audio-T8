"""Real Core, synchronous fixture adapter for assertions made after execute().

Older Core writes the result onto PromptExecutor. Newer Core returns a separate
PromptRun, including for errors and interruptions. Keep that exact result for
the legacy sequential test harness only. Never patch Core or async workers.
"""
import execution


class SyncPromptExecutor(execution.PromptExecutor):
    def execute(self, *args, **kwargs):
        run = super().execute(*args, **kwargs)
        if run is not None:
            self.success = run.success
            self.status_messages = run.status_messages
            self.history_result = run.history_result
        return run
