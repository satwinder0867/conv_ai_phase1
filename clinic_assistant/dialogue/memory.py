"""Session stores that persist `DialogueState` between turns."""
from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Optional, Protocol

from clinic_assistant.dialogue.state import DialogueState


class SessionStore(Protocol):
    """Storage interface used by the dialogue manager."""

    def load(self, session_id: str) -> Optional[DialogueState]: ...
    def save(self, state: DialogueState) -> None: ...
    def delete(self, session_id: str) -> None: ...


class InMemoryStore:
    """Process-local store. States are kept as JSON so each load returns an independent copy."""

    def __init__(self) -> None:
        self._data: dict[str, str] = {}

    def load(self, session_id: str) -> Optional[DialogueState]:
        """Return the saved state, or None for a new session."""
        raw = self._data.get(session_id)
        return DialogueState.model_validate_json(raw) if raw else None

    def save(self, state: DialogueState) -> None:
        """Persist the state, replacing any previous version."""
        self._data[state.session_id] = state.model_dump_json()

    def delete(self, session_id: str) -> None:
        """Forget a session. Unknown ids are ignored."""
        self._data.pop(session_id, None)


class SQLiteStore:
    """Durable store: one row per session, safe to share across threads."""

    def __init__(self, path: str | Path = "sessions.db") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        with self._conn:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS sessions ("
                " session_id TEXT PRIMARY KEY,"
                " state_json TEXT NOT NULL,"
                " updated_at TEXT NOT NULL)"
            )

    def load(self, session_id: str) -> Optional[DialogueState]:
        """Return the saved state, or None for a new session."""
        with self._lock:
            row = self._conn.execute(
                "SELECT state_json FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        return DialogueState.model_validate_json(row[0]) if row else None

    def save(self, state: DialogueState) -> None:
        """Insert or update the session row in one transaction."""
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO sessions (session_id, state_json, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(session_id) DO UPDATE SET state_json = excluded.state_json, "
                "updated_at = excluded.updated_at",
                (state.session_id, state.model_dump_json(), state.updated_at),
            )

    def delete(self, session_id: str) -> None:
        """Remove a session row. Unknown ids are ignored."""
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
