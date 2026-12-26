"""PySide6 background thread workers with progress and cancellation support."""

from __future__ import annotations

import threading
from PySide6.QtCore import QObject, Signal

from core.config import AppConfig
from core.logging_config import get_logger
from core.workflow_engine import WorkflowCancelled, run_automated_workflow

log = get_logger("workers")


class WorkflowWorker(QObject):
    """Runs the automated analysis workflow off the UI thread."""

    progress = Signal(int, str)
    finished = Signal(object)
    cancelled = Signal(str)
    failed = Signal(str)

    def __init__(self, df, dataset_name: str, config: AppConfig | None = None, run_ml: bool | None = None):
        super().__init__()
        self._df = df
        self._dataset_name = dataset_name
        self._config = config
        self._run_ml = run_ml
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            result = run_automated_workflow(
                self._df,
                dataset_name=self._dataset_name,
                config=self._config,
                run_ml=self._run_ml,
                progress_cb=lambda pct, msg: self.progress.emit(pct, msg),
                cancel_event=self._cancel_event,
            )
            self.finished.emit(result)
        except WorkflowCancelled as exc:
            log.info("Workflow cancelled for '%s'", self._dataset_name)
            self.cancelled.emit(str(exc))
        except Exception as exc:
            log.exception("Background workflow failed for '%s'", self._dataset_name)
            self.failed.emit(str(exc))
