"""Backend-side input checks: the backend never trusts values passed in by the caller."""
from __future__ import annotations

import re
from datetime import date as Date
from typing import Optional

SLOT_MINUTES = 30

_TIME = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")
_PHONE = re.compile(r"^\d{10}$")
_BOOKING_ID = re.compile(r"^CC-(\d+)$")


class InvalidRequest(ValueError):
    """The caller passed a value the backend refuses to act on."""


def parse_date(iso: str, today: Optional[Date] = None) -> Date:
    """ISO 'YYYY-MM-DD' -> date; rejects malformed values and past dates."""
    try:
        day = Date.fromisoformat(iso)
    except (TypeError, ValueError):
        raise InvalidRequest(f"invalid_date:{iso!r}") from None
    if today is not None and day < today:
        raise InvalidRequest(f"date_in_past:{iso}")
    return day


def check_time(hhmm: str, on_grid: bool = False) -> int:
    """'HH:MM' -> minutes since midnight; rejects malformed (and, with `on_grid`, off-grid) times."""
    m = _TIME.match(hhmm or "")
    if not m:
        raise InvalidRequest(f"invalid_time:{hhmm!r}")
    minutes = int(m.group(1)) * 60 + int(m.group(2))
    if on_grid and minutes % SLOT_MINUTES:
        raise InvalidRequest(f"invalid_time:{hhmm} is not on a {SLOT_MINUTES}-minute boundary")
    return minutes


def check_phone(phone: Optional[str]) -> Optional[str]:
    """None or a 10-digit number; the value itself is never put in the error message."""
    if phone is not None and not _PHONE.match(phone):
        raise InvalidRequest("invalid_phone")
    return phone


def booking_number(booking_id: str) -> Optional[int]:
    """'CC-1001' -> 1001, or None for anything else."""
    m = _BOOKING_ID.match(booking_id or "")
    return int(m.group(1)) if m else None
