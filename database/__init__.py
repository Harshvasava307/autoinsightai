"""Local SQLite persistence package for projects and analysis history."""

from database.history import HistoryManager, default_db_path

__all__ = ["HistoryManager", "default_db_path"]
