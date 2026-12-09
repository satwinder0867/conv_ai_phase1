"""SQLite booking store. A partial unique index makes double booking impossible at the database level."""
from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union

ID_OFFSET = 1000  # booking ids start at CC-1001

_SCHEMA = """
CREATE TABLE IF NOT EXISTS bookings (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    doctor       TEXT NOT NULL,
    date         TEXT NOT NULL,
    time         TEXT NOT NULL,
    session_id   TEXT NOT NULL,
    service      TEXT,
    patient_name TEXT,
    phone        TEXT,
    status       TEXT NOT NULL DEFAULT 'active',
    created_at   TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS one_active_booking_per_slot
    ON bookings(doctor, date, time) WHERE status = 'active';
"""


class BookingStore:
    """Bookings persisted in SQLite; use ':memory:' for tests."""

    def __init__(self, path: Union[str, Path] = ":memory:"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA)

    def is_booked(self, doctor: str, date: str, time: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM bookings WHERE doctor=? AND date=? AND time=? AND status='active'",
                (doctor, date, time)).fetchone()
        return row is not None

    def insert(self, doctor: str, date: str, time: str, session_id: str,
               service: Optional[str], patient_name: Optional[str],
               phone: Optional[str]) -> Optional[int]:
        """New booking number, or None if the slot already has an active booking."""
        try:
            with self._lock, self._conn:
                cur = self._conn.execute(
                    "INSERT INTO bookings (doctor, date, time, session_id, service, patient_name,"
                    " phone, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (doctor, date, time, session_id, service, patient_name, phone,
                     datetime.now(timezone.utc).isoformat(timespec="seconds")))
        except sqlite3.IntegrityError:
            return None
        return cur.lastrowid + ID_OFFSET

    def cancel(self, number: int) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE bookings SET status='cancelled' WHERE id=? AND status='active'",
                (number - ID_OFFSET,))
        return cur.rowcount == 1

    def list(self, session_id: Optional[str] = None) -> list[dict[str, Any]]:
        """Active bookings, phone masked."""
        sql = "SELECT * FROM bookings WHERE status='active'"
        args: tuple = ()
        if session_id is not None:
            sql += " AND session_id=?"
            args = (session_id,)
        with self._lock:
            rows = self._conn.execute(sql + " ORDER BY date, time", args).fetchall()
        return [{
            "booking_id": f"CC-{r['id'] + ID_OFFSET}", "doctor": r["doctor"], "date": r["date"],
            "time": r["time"], "service": r["service"], "patient_name": r["patient_name"],
            "phone": f"******{r['phone'][-4:]}" if r["phone"] else None,
        } for r in rows]

    def close(self) -> None:
        self._conn.close()
