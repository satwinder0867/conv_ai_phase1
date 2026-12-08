"""Conversation memory: where DialogueState lives between turns.

Two interchangeable stores:
* `InMemoryStore` - a dict; fastest, used by tests and the CLI by default.
* `SQLiteStore`   - one row per session (state serialised as JSON), so a
  conversation survives an app restart and several users can talk at once.
  Standard-library sqlite3 only: nothing to install on Prayogshala.
"""
from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Optional, Protocol

from clinic_assistant.dialogue.state import DialogueState


class SessionStore(Protocol):
    def load(self, session_id: str) -> Optional[DialogueState]: ...
    def save(self, state: DialogueState) -> None: ...
    def delete(self, session_id: str) -> None: ...


class InMemoryStore:
    def __init__(self) -> None:
        self._data: dict[str, str] = {}

    # Stored as JSON (not the live object) so a failed turn cannot leave a
    # half-modified state behind: the manager always works on a fresh copy.
    def load(self, session_id: str) -> Optional[DialogueState]:
        raw = self._data.get(session_id)
        return DialogueState.model_validate_json(raw) if raw else None

    def save(self, state: DialogueState) -> None:
        self._data[state.session_id] = state.model_dump_json()

    def delete(self, session_id: str) -> None:
        self._data.pop(session_id, None)


class SQLiteStore:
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
        with self._lock:
            row = self._conn.execute(
                "SELECT state_json FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        return DialogueState.model_validate_json(row[0]) if row else None

    def save(self, state: DialogueState) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO sessions (session_id, state_json, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(session_id) DO UPDATE SET state_json = excluded.state_json, "
                "updated_at = excluded.updated_at",
                (state.session_id, state.model_dump_json(), state.updated_at),
            )

    def delete(self, session_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))

    def close(self) -> None:
        self._conn.close()
