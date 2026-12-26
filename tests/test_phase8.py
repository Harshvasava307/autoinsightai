import threading
from pathlib import Path
import tempfile
import pandas as pd

from core.config import AppConfig, load_config, save_config
from core.logging_config import setup_logging
from core.memory_optimizer import optimize_dataframe
from core.workflow_engine import WorkflowCancelled, run_automated_workflow
from database.history import HistoryManager
from tests.test_phase3 import _sample_sales_df


def test_config_round_trip_and_recent_files():
    with tempfile.TemporaryDirectory() as tmp:
        cfg_path = Path(tmp) / "config.json"
        cfg = AppConfig(default_theme="plotly_dark", author_name="Analyst", iqr_multiplier=2.0)
        cfg.add_recent_file("C:/data/sales.csv")
        cfg.add_recent_file("C:/data/customers.xlsx")
        cfg.add_recent_file("C:/data/sales.csv")
        save_config(cfg, cfg_path)

        loaded = load_config(cfg_path)
        assert loaded.default_theme == "plotly_dark"
        assert loaded.author_name == "Analyst"
        assert loaded.iqr_multiplier == 2.0
        assert loaded.recent_files[0].endswith("sales.csv")
        assert len(loaded.recent_files) == 2


def test_logging_writes_to_file():
    with tempfile.TemporaryDirectory() as tmp:
        log_file = Path(tmp) / "test.log"
        logger = setup_logging(log_file=log_file)
        logger.info("Phase 8 logging verification")
        assert log_file.exists()
        assert "Phase 8 logging verification" in log_file.read_text(encoding="utf-8")
        # Release file handle before Windows TemporaryDirectory cleanup.
        for handler in list(logger.handlers):
            if getattr(handler, "baseFilename", None) == str(log_file):
                handler.close()
                logger.removeHandler(handler)


def test_memory_optimizer_reduces_footprint():
    n = 500
    df = pd.DataFrame(
        {
            "small_int": [i % 10 for i in range(n)],
            "region": ["North", "South", "East", "West"] * (n // 4),
            "price": [float(i) * 1.5 for i in range(n)],
        }
    )
    opt_df, report = optimize_dataframe(df, convert_categories=True)
    assert report.after_mb < report.before_mb
    assert report.saved_pct > 0
    assert str(opt_df["small_int"].dtype) == "int8"
    assert str(opt_df["region"].dtype) == "category"
    # Original DataFrame must remain untouched.
    assert str(df["small_int"].dtype) == "int64"


def test_sqlite_history_manager_crud():
    with tempfile.TemporaryDirectory() as tmp:
        db = HistoryManager(Path(tmp) / "history.db")
        pid = db.create_project("Q4 Review", notes="Executive analysis")
        assert pid >= 1
        assert len(db.list_projects()) == 1

        sid = db.record_session(
            dataset_name="BMW Sales",
            row_count=12,
            col_count=8,
            dataset_type="Transaction",
            source_path="sales.csv",
            summary={"total_sec": 0.12},
            project_id=pid,
        )
        assert sid >= 1
        df_hist = db.sessions_dataframe(project_id=pid)
        assert len(df_hist) == 1
        assert df_hist.iloc[0]["project"] == "Q4 Review"

        stats = db.get_stats()
        assert stats["projects"] == 1 and stats["sessions"] == 1

        db.delete_session(sid)
        assert len(db.list_sessions()) == 0
        db.delete_project(pid)
        assert len(db.list_projects()) == 0


def test_automated_workflow_progress_and_cancellation():
    df = _sample_sales_df()
    events = []
    result = run_automated_workflow(
        df,
        dataset_name="BMW Sales",
        run_ml=False,
        progress_cb=lambda pct, msg: events.append((pct, msg)),
    )
    assert result.total_sec >= 0
    assert events[-1][0] == 100
    assert result.insights_briefing.insights
    assert "schema_detection" in result.timings_sec
    assert "statistical_analysis" in result.timings_sec

    cancel_flag = threading.Event()
    cancel_flag.set()
    try:
        run_automated_workflow(df, dataset_name="Cancelled", cancel_event=cancel_flag)
        raise AssertionError("Expected WorkflowCancelled to be raised")
    except WorkflowCancelled:
        pass
