"""SQLite-backed local project and analysis session history manager."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import json
from pathlib import Path
import sqlite3
import pandas as pd

from core.config import get_app_data_dir


def default_db_path() -> Path:
    return get_app_data_dir() / "autoinsight.db"


class HistoryManager:
    """Manages local projects, analysis sessions, and exported report references in SQLite."""

    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path) if db_path else default_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self):
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS analysis_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id INTEGER,
                    dataset_name TEXT NOT NULL,
                    source_path TEXT DEFAULT '',
                    row_count INTEGER NOT NULL,
                    col_count INTEGER NOT NULL,
                    dataset_type TEXT DEFAULT '',
                    summary_json TEXT DEFAULT '{}',
                    report_pdf_path TEXT DEFAULT '',
                    report_xlsx_path TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE SET NULL
                )
                """
            )

    def create_project(self, name: str, notes: str = "") -> int:
        clean = name.strip()
        if not clean:
            raise ValueError("Project name cannot be empty.")
        now = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO projects (name, notes, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET notes=excluded.notes, updated_at=excluded.updated_at
                """,
                (clean, notes.strip(), now, now),
            )
            row = conn.execute("SELECT id FROM projects WHERE name = ?", (clean,)).fetchone()
            return int(row["id"] if row else cur.lastrowid)

    def list_projects(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM projects ORDER BY updated_at DESC").fetchall()
            return [dict(r) for r in rows]

    def delete_project(self, project_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM projects WHERE id = ?", (int(project_id),))

    def record_session(
        self,
        dataset_name: str,
        row_count: int,
        col_count: int,
        dataset_type: str = "",
        source_path: str = "",
        summary: dict | None = None,
        project_id: int | None = None,
        report_pdf_path: str = "",
        report_xlsx_path: str = "",
    ) -> int:
        now = datetime.now().isoformat(timespec="seconds")
        summary_json = json.dumps(summary or {}, default=str)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO analysis_sessions (
                    project_id, dataset_name, source_path, row_count, col_count,
                    dataset_type, summary_json, report_pdf_path, report_xlsx_path, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    project_id,
                    dataset_name,
                    source_path,
                    int(row_count),
                    int(col_count),
                    dataset_type,
                    summary_json,
                    report_pdf_path,
                    report_xlsx_path,
                    now,
                ),
            )
            if project_id is not None:
                conn.execute("UPDATE projects SET updated_at = ? WHERE id = ?", (now, int(project_id)))
            return int(cur.lastrowid)

    def list_sessions(self, project_id: int | None = None, limit: int = 100) -> list[dict]:
        with self._connect() as conn:
            if project_id is not None:
                rows = conn.execute(
                    """
                    SELECT s.*, p.name AS project_name
                    FROM analysis_sessions s
                    LEFT JOIN projects p ON s.project_id = p.id
                    WHERE s.project_id = ?
                    ORDER BY s.id DESC
                    LIMIT ?
                    """,
                    (int(project_id), int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT s.*, p.name AS project_name
                    FROM analysis_sessions s
                    LEFT JOIN projects p ON s.project_id = p.id
                    ORDER BY s.id DESC
                    LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                try:
                    d["summary"] = json.loads(d.get("summary_json") or "{}")
                except Exception:
                    d["summary"] = {}
                out.append(d)
            return out

    def sessions_dataframe(self, project_id: int | None = None, limit: int = 100) -> pd.DataFrame:
        sessions = self.list_sessions(project_id=project_id, limit=limit)
        if not sessions:
            return pd.DataFrame(
                columns=["id", "created_at", "project", "dataset_name", "dataset_type", "rows", "columns", "source_path"]
            )
        return pd.DataFrame(
            [
                {
                    "id": s["id"],
                    "created_at": s["created_at"],
                    "project": s.get("project_name") or "(Default)",
                    "dataset_name": s["dataset_name"],
                    "dataset_type": s["dataset_type"],
                    "rows": s["row_count"],
                    "columns": s["col_count"],
                    "source_path": s["source_path"],
                }
                for s in sessions
            ]
        )

    def delete_session(self, session_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM analysis_sessions WHERE id = ?", (int(session_id),))

    def get_stats(self) -> dict:
        with self._connect() as conn:
            projects = int(conn.execute("SELECT COUNT(*) FROM projects").fetchone()[0])
            sessions = int(conn.execute("SELECT COUNT(*) FROM analysis_sessions").fetchone()[0])
            return {"projects": projects, "sessions": sessions, "db_path": str(self.db_path)}
