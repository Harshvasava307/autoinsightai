"""User configuration and preferences management for AutoInsight AI."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import tempfile

APP_NAME = "AutoInsightAI"
APP_VERSION = "1.0.0"


def get_app_data_dir() -> Path:
    """Return a writable per-user application data directory, with safe fallback."""
    candidates = []
    if os.name == "nt":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        candidates.append(Path(base) / APP_NAME)
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
        candidates.append(Path(base) / APP_NAME)
    candidates.append(Path(tempfile.gettempdir()) / APP_NAME)

    for target in candidates:
        try:
            target.mkdir(parents=True, exist_ok=True)
            return target
        except OSError:
            continue
    return Path.cwd()


@dataclass
class AppConfig:
    """Persistent user preferences and analysis defaults."""

    default_theme: str = "plotly_white"
    default_palette: str = "AutoInsight Blue"
    default_report_template: str = "full_bi"
    author_name: str = "AutoInsight AI"
    organization: str = ""
    optimize_memory: bool = True
    auto_run_ml: bool = False
    iqr_multiplier: float = 1.5
    z_threshold: float = 3.0
    max_preview_rows: int = 200
    include_raw_in_excel: bool = True
    recent_files: list[str] = field(default_factory=list)

    def add_recent_file(self, file_path: str, limit: int = 10) -> None:
        normalized = str(Path(file_path))
        self.recent_files = [p for p in self.recent_files if p != normalized]
        self.recent_files.insert(0, normalized)
        self.recent_files = self.recent_files[:limit]


def default_config_path() -> Path:
    return get_app_data_dir() / "config.json"


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load AppConfig from JSON, returning defaults if missing or invalid."""
    cfg_path = Path(path) if path else default_config_path()
    if not cfg_path.exists():
        return AppConfig()
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return AppConfig()
        valid_fields = set(AppConfig.__dataclass_fields__.keys())
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return AppConfig(**filtered)
    except Exception:
        return AppConfig()


def save_config(config: AppConfig, path: str | Path | None = None) -> Path:
    """Persist AppConfig safely as formatted JSON."""
    cfg_path = Path(path) if path else default_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    return cfg_path
