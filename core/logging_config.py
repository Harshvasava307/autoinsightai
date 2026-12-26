"""Rotating file logging and global error handling for production builds."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sys

from core.config import get_app_data_dir

LOGGER_NAME = "autoinsight"
_CONFIGURED = False


def get_log_path() -> Path:
    log_dir = get_app_data_dir() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / "autoinsight.log"


def setup_logging(log_file: str | Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Configure rotating file + console logging once for the application."""
    global _CONFIGURED
    logger = logging.getLogger(LOGGER_NAME)
    if _CONFIGURED and log_file is None:
        return logger

    logger.setLevel(level)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s.%(module)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    target = Path(log_file) if log_file else get_log_path()
    target.parent.mkdir(parents=True, exist_ok=True)

    # Avoid duplicating handlers if called repeatedly in tests.
    if not any(isinstance(h, RotatingFileHandler) and Path(h.baseFilename) == target for h in logger.handlers):
        file_handler = RotatingFileHandler(target, maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, RotatingFileHandler) for h in logger.handlers):
        stream_handler = logging.StreamHandler(sys.stderr)
        stream_handler.setFormatter(fmt)
        stream_handler.setLevel(logging.WARNING)
        logger.addHandler(stream_handler)

    _CONFIGURED = True
    return logger


def get_logger(name: str = "") -> logging.Logger:
    """Return a named logger without creating filesystem side effects at import time."""
    return logging.getLogger(f"{LOGGER_NAME}.{name}" if name else LOGGER_NAME)


def install_exception_hook(logger: logging.Logger | None = None) -> None:
    """Log uncaught exceptions cleanly instead of losing tracebacks in GUI builds."""
    log = logger or get_logger("crash")

    def _hook(exc_type, exc_value, exc_traceback):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return
        log.critical("Unhandled exception", exc_info=(exc_type, exc_value, exc_traceback))
        sys.__excepthook__(exc_type, exc_value, exc_traceback)

    sys.excepthook = _hook
