"""Deterministic date / time / weekday resolution.

Why not just ask the LLM? Dates are where LLMs silently go wrong, and these
patterns are cheap to get exactly right. The LLM is only consulted for vague
expressions ("sometime next week") that these rules deliberately refuse.

Conventions (document these in the report):
* `today` is always passed in, so tests are deterministic.
* A bare weekday ("Friday") or "next Friday" = the first such day strictly AFTER
  today. "this Friday" = on or after today.
* Day-first numeric dates (India): 05/12/2026 is 5 December.
* A day+month with no year that has already passed rolls to next year.
* "yesterday" and "last Friday" resolve to past dates; validation then rejects them.
"""
from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Optional

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8,
    "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}
_MONTH_RE = "|".join(sorted(_MONTHS, key=len, reverse=True))
_WD_RE = "|".join(WEEKDAYS)


def _safe_date(y: int, m: int, d: int) -> Optional[date]:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def _next_weekday(today: date, wd: int, *, allow_today: bool) -> date:
    delta = (wd - today.weekday()) % 7
    if delta == 0 and not allow_today:
        delta = 7
    return today + timedelta(days=delta)


def resolve_weekday(text: str) -> Optional[str]:
    """Return a weekday name mentioned in the text ('saturdays' -> 'saturday')."""
    m = re.search(rf"\b({_WD_RE})s?\b", text.lower())
    return m.group(1) if m else None


def resolve_date(text: str, today: date) -> Optional[date]:
    """Return the date the text refers to, or None if there is no exact one."""
    t = text.lower()

    # 1. ISO date: 2026-12-11
    m = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", t)
    if m:
        return _safe_date(int(m[1]), int(m[2]), int(m[3]))

    # 2. Relative keywords (longest first so "day after tomorrow" wins). Past ones are
    #    resolved too, so validation can reject them instead of silently ignoring them.
    if re.search(r"\bday before yesterday\b", t):
        return today - timedelta(days=2)
    if re.search(r"\byesterday\b", t):
        return today - timedelta(days=1)
    if re.search(r"\bday after tomorrow\b", t):
        return today + timedelta(days=2)
    if re.search(r"\b(tomorrow|tmrw|tmw)\b", t):
        return today + timedelta(days=1)
    if re.search(r"\b(today|tonight)\b", t):
        return today

    # 3. "last friday" = the most recent such day strictly before today.
    m = re.search(rf"\blast\s+({_WD_RE})\b", t)
    if m:
        delta = (today.weekday() - WEEKDAYS.index(m[1])) % 7 or 7
        return today - timedelta(days=delta)

    # 4. "this friday" / "next friday" / bare "friday"
    m = re.search(rf"\b(this|next)?\s*({_WD_RE})\b", t)
    if m:
        wd = WEEKDAYS.index(m[2])
        return _next_weekday(today, wd, allow_today=(m[1] == "this"))

    # 5. "11 dec", "11th of december 2026"
    m = re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_RE})\b(?:\s+(\d{{4}}))?", t)
    if m:
        return _with_year(int(m[1]), _MONTHS[m[2]], m[3], today)
    # 6. "dec 11", "december 11th, 2026"
    m = re.search(rf"\b({_MONTH_RE})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s+(\d{{4}}))?", t)
    if m:
        return _with_year(int(m[2]), _MONTHS[m[1]], m[3], today)

    # 7. Numeric day-first: 11/12/2026, 11-12-2026, 11/12
    m = re.search(r"\b(\d{1,2})[/-](\d{1,2})(?:[/-](\d{2,4}))?\b", t)
    if m:
        year = m[3]
        if year and len(year) == 2:
            year = "20" + year
        return _with_year(int(m[1]), int(m[2]), year, today)

    return None


def _with_year(day: int, month: int, year: Optional[str], today: date) -> Optional[date]:
    if year:
        return _safe_date(int(year), month, day)
    d = _safe_date(today.year, month, day)
    if d is not None and d < today:
        d = _safe_date(today.year + 1, month, day)
    return d


_TIME_COLON = re.compile(r"\b(\d{1,2}):(\d{2})\s*(am|pm)?\b")
_TIME_AMPM = re.compile(r"\b(\d{1,2})\s*(am|pm)\b")
# "2.30pm" / "at 2.30": a dot separator only counts with am/pm or a leading "at",
# so "9.12" on its own is never read as a time.
_TIME_DOT = re.compile(r"\b(\d{1,2})\.(\d{2})\s*(am|pm)\b|\bat\s+(\d{1,2})\.(\d{2})\b")


def resolve_time(text: str) -> Optional[str]:
    """Return 'HH:MM' (24h) or None.

    Accepts '10:30', '10:30 pm', '2.30pm', 'at 2.30', '2pm', '14:00', 'noon'. A bare '5' is NOT a
    time (could be a date or a count) - that ambiguity goes to the LLM.
    """
    t = text.lower()
    if re.search(r"\bnoon\b", t):
        return "12:00"
    m = _TIME_COLON.search(t)
    d = None if m else _TIME_DOT.search(t)
    if m:
        hour, minute, ampm = int(m[1]), int(m[2]), m[3]
    elif d:
        hour, minute, ampm = (int(d[1]), int(d[2]), d[3]) if d[1] else (int(d[4]), int(d[5]), None)
    else:
        m = _TIME_AMPM.search(t)
        if not m:
            return None
        hour, minute, ampm = int(m[1]), 0, m[2]
    if minute > 59:
        return None
    if ampm:
        if not 1 <= hour <= 12:
            return None
        hour = hour % 12 + (12 if ampm == "pm" else 0)
    elif hour > 23:
        return None
    return f"{hour:02d}:{minute:02d}"


# Vague time words the rules refuse to resolve -> signal "ask the LLM".
VAGUE_TIME = re.compile(
    r"\b(next week|this week|sometime|whenever|morning|afternoon|evening|"
    r"later|earlier|soon|weekend|next month|end of (the )?(week|month))\b",
    re.IGNORECASE,
)
