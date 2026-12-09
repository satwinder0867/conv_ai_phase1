"""Settings for the HTTP API.

LLM and directory settings stay in `clinic_assistant.config`; this file only holds what the
web layer adds: which NLU mode to run, an optional fixed date for reproducible demos, where
to keep sessions, how long a message may be, and the URL prefix when running behind a proxy.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from typing import Optional

NLU_MODES = ("hybrid", "rules", "llm")


@dataclass(frozen=True)
class ApiSettings:
    mode: str = "hybrid"                  # NLU mode; "rules" also switches the LLM off entirely
    today: Optional[str] = None           # ISO date pinned for demos and tests; None = real today
    db_path: Optional[str] = None         # SQLite file for sessions; None = in memory
    max_message_chars: int = 1000         # longer messages are rejected with 413
    root_path: str = ""                   # URL prefix when served behind a proxy, e.g. /proxy/8000

    def __post_init__(self) -> None:
        if self.mode not in NLU_MODES:
            raise ValueError(f"mode must be one of {NLU_MODES}, got {self.mode!r}")
        if self.today is not None:
            date.fromisoformat(self.today)  # raises ValueError on a bad date
        if self.max_message_chars < 1:
            raise ValueError("max_message_chars must be at least 1")
        if self.root_path and not self.root_path.startswith("/"):
            raise ValueError("root_path must start with '/'")


def load_api_settings(env: dict[str, str] | None = None) -> ApiSettings:
    """Build ApiSettings from API_* environment variables (or a dict, for tests)."""
    e = os.environ if env is None else env
    return ApiSettings(
        mode=(e.get("API_MODE") or "hybrid").strip().lower(),
        today=e.get("API_TODAY") or None,
        db_path=e.get("API_DB_PATH") or None,
        max_message_chars=int(e.get("API_MAX_MESSAGE_CHARS") or 1000),
        root_path=(e.get("API_ROOT_PATH") or "").rstrip("/"),
    )
