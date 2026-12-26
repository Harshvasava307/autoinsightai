"""End-to-end automated analysis workflow with progress reporting and cancellation."""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
from typing import Callable
import pandas as pd

from core.config import AppConfig
from core.logging_config import get_logger
from core.memory_optimizer import MemoryReport, optimize_dataframe
from core.schema_detector import classify_dataset, detect_schema
from engines.analysis_engine import AnalysisResult, run_full_analysis
from engines.insights_engine import InsightBriefing, generate_insights
from engines.ml_pipeline import ExperimentResult, run_auto_ml

log = get_logger("workflow")


class WorkflowCancelled(Exception):
    """Raised when the user cancels a running automated workflow."""


@dataclass
class WorkflowResult:
    """Complete output of the automated analysis pipeline."""

    dataset_name: str
    dataframe: pd.DataFrame
    memory_report: MemoryReport | None
    analysis_result: AnalysisResult
    insights_briefing: InsightBriefing
    ml_experiment: ExperimentResult | None
    timings_sec: dict[str, float] = field(default_factory=dict)
    total_sec: float = 0.0


def _check_cancel(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise WorkflowCancelled("Analysis workflow was cancelled by the user.")


def _emit(progress_cb: Callable[[int, str], None] | None, percent: int, message: str) -> None:
    if progress_cb is not None:
        progress_cb(int(percent), message)


def run_automated_workflow(
    df: pd.DataFrame,
    dataset_name: str = "Dataset",
    config: AppConfig | None = None,
    run_ml: bool | None = None,
    progress_cb: Callable[[int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> WorkflowResult:
    """Execute Phases 2 -> 3 -> 5 (optional) -> 7 with timings, progress, and cancellation."""
    cfg = config or AppConfig()
    should_run_ml = cfg.auto_run_ml if run_ml is None else run_ml
    timings: dict[str, float] = {}
    t_start = time.perf_counter()

    log.info("Starting automated workflow for '%s' (%d rows x %d cols)", dataset_name, len(df), len(df.columns))

    # Stage 1: Memory optimization.
    _check_cancel(cancel_event)
    _emit(progress_cb, 10, "Optimizing dataset memory...")
    t0 = time.perf_counter()
    mem_report = None
    work_df = df
    if cfg.optimize_memory and not df.empty:
        work_df, mem_report = optimize_dataframe(df, downcast_float=False, convert_categories=False)
    timings["memory_optimize"] = round(time.perf_counter() - t0, 4)

    # Stage 2: Schema detection & dataset classification.
    _check_cancel(cancel_event)
    _emit(progress_cb, 25, "Detecting schema, semantic roles, and dataset type...")
    t0 = time.perf_counter()
    schema = detect_schema(work_df)
    classification = classify_dataset(work_df, schema)
    timings["schema_detection"] = round(time.perf_counter() - t0, 4)

    # Stage 3: Full Phase 3 statistical & analytical engine.
    _check_cancel(cancel_event)
    _emit(progress_cb, 50, "Running statistical, outlier, correlation, and pivot engines...")
    t0 = time.perf_counter()
    analysis_result = run_full_analysis(
        work_df,
        dataset_name=dataset_name,
        schema=schema,
        classification=classification,
        iqr_multiplier=cfg.iqr_multiplier,
        z_threshold=cfg.z_threshold,
    )
    timings["statistical_analysis"] = round(time.perf_counter() - t0, 4)

    # Stage 4: Optional Phase 5 Auto-ML experimentation.
    ml_experiment = None
    if should_run_ml and not work_df.empty:
        _check_cancel(cancel_event)
        _emit(progress_cb, 72, "Running automated machine learning experimentation...")
        t0 = time.perf_counter()
        try:
            _, ml_experiment, _ = run_auto_ml(work_df, dataset_name=dataset_name, schema=schema)
        except Exception as exc:
            log.warning("Auto-ML skipped for '%s': %s", dataset_name, exc)
        timings["ml_experiment"] = round(time.perf_counter() - t0, 4)

    # Stage 5: Phase 7 grounded insights & anomalies.
    _check_cancel(cancel_event)
    _emit(progress_cb, 90, "Generating evidence-grounded insights and recommendations...")
    t0 = time.perf_counter()
    briefing = generate_insights(
        work_df,
        dataset_name=dataset_name,
        analysis_result=analysis_result,
        ml_experiment=ml_experiment,
    )
    timings["insights"] = round(time.perf_counter() - t0, 4)

    total = round(time.perf_counter() - t_start, 4)
    _emit(progress_cb, 100, f"Analysis complete ({total:.2f}s).")
    log.info("Finished workflow for '%s' in %.3fs", dataset_name, total)

    return WorkflowResult(
        dataset_name=dataset_name,
        dataframe=work_df,
        memory_report=mem_report,
        analysis_result=analysis_result,
        insights_briefing=briefing,
        ml_experiment=ml_experiment,
        timings_sec=timings,
        total_sec=total,
    )
