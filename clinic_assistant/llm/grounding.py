"""Grounding check: is every concrete claim in an LLM reply backed by the facts?

The LLM may rephrase, but it must not introduce a time, date, weekday, doctor
or reference number that the backend did not supply. We extract those "claims"
from the reply with regexes and compare them to the claims present in `facts`.
Any claim not in the facts => violation => the renderer falls back to a template.

This is a precision-oriented safety net, not a proof: it cannot catch every
false sentence ("we are the best clinic"), only fabricated specifics.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Any

from clinic_assistant.nlu import dates

_MONTH_NAMES = {k: v for k, v in dates._MONTHS.items()}  # reuse the month table
_MONTH_RE = "|".join(sorted(_MONTH_NAMES, key=len, reverse=True))

_TIME_RE = re.compile(r"\b\d{1,2}:\d{2}\s*(?:am|pm)?\b|\b\d{1,2}\s*(?:am|pm)\b", re.IGNORECASE)
_ISO_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_DAY_MONTH = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_RE})\b", re.IGNORECASE)
_MONTH_DAY = re.compile(rf"\b({_MONTH_RE})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b", re.IGNORECASE)
_WEEKDAY_RE = re.compile(rf"\b({'|'.join(dates.WEEKDAYS)})s?\b", re.IGNORECASE)
_DOCTOR_RE = re.compile(r"\bDr\.?\s+([A-Z][a-z]+)")
_REF_RE = re.compile(r"\b[A-Z]{2,}-?\d{2,}\b")
_ADVICE_RE = re.compile(
    r"\byou should (take|try)\b|\bi recommend (taking|that you take)\b|\bdosage\b|\b\d+\s?mg\b|"
    r"\byou (probably |likely )?have\b.*\b(infection|flu|condition|disease)\b", re.IGNORECASE)

MAX_REPLY_CHARS = 600

# How a reply refers to each detail it may ask for.
_ASKS_FOR = {
    "patient_name": re.compile(r"\bname\b", re.IGNORECASE),
    "phone": re.compile(r"\b(phone|mobile|contact|number)\b", re.IGNORECASE),
    "date": re.compile(r"\b(date|day|when)\b", re.IGNORECASE),
    "time": re.compile(r"\b(time|when)\b", re.IGNORECASE),
    "doctor": re.compile(r"\b(doctor|specialt\w*|specialist)\b", re.IGNORECASE),
}


def _scalars(v: Any):
    if isinstance(v, dict):
        for x in v.values():
            yield from _scalars(x)
    elif isinstance(v, (list, tuple)):
        for x in v:
            yield from _scalars(x)
    elif v is not None:
        yield str(v)


def _fact_claims(facts: dict) -> dict[str, set]:
    """Everything the facts allow the reply to mention."""
    times: set[str] = set()
    iso_dates: set[str] = set()
    month_days: set[tuple[int, int]] = set()
    weekdays: set[str] = set()
    names: set[str] = set()
    refs: set[str] = set()
    for s in _scalars(facts):
        for m in _ISO_RE.findall(s):
            iso_dates.add(m)
            try:
                d = date.fromisoformat(m)
            except ValueError:
                continue
            month_days.add((d.month, d.day))
            weekdays.add(dates.WEEKDAYS[d.weekday()])
        for m in _TIME_RE.findall(s):
            t = dates.resolve_time(m)
            if t:
                times.add(t)
        for m in re.findall(r"\b\d{2}:\d{2}\b", s):
            times.add(m)
        for m in _WEEKDAY_RE.findall(s):
            weekdays.add(m.lower())
        for m in re.findall(r"[A-Za-z]{3,}", s):
            names.add(m.lower())
        refs.update(_REF_RE.findall(s))
    return {"times": times, "iso": iso_dates, "month_days": month_days,
            "weekdays": weekdays, "names": names, "refs": refs}


def find_violations(reply: str, facts: dict) -> list[str]:
    """Return a list of problems; empty list means the reply is grounded."""
    problems: list[str] = []
    if not reply.strip():
        return ["empty_reply"]
    if len(reply) > MAX_REPLY_CHARS:
        problems.append("reply_too_long")
    if _ADVICE_RE.search(reply):
        problems.append("medical_advice")

    allowed = _fact_claims(facts)

    for m in _TIME_RE.findall(reply):
        t = dates.resolve_time(m)
        if t is not None and t not in allowed["times"]:
            problems.append(f"ungrounded_time:{m.strip()}")
    for m in _ISO_RE.findall(reply):
        if m not in allowed["iso"]:
            problems.append(f"ungrounded_date:{m}")
    for pat, order in ((_DAY_MONTH, ("d", "m")), (_MONTH_DAY, ("m", "d"))):
        for g in pat.findall(reply):
            day, mon = (int(g[0]), _MONTH_NAMES[g[1].lower()]) if order == ("d", "m") \
                else (int(g[1]), _MONTH_NAMES[g[0].lower()])
            if (mon, day) not in allowed["month_days"]:
                problems.append(f"ungrounded_date:{day}/{mon}")
    for wd in _WEEKDAY_RE.findall(reply):
        if wd.lower() not in allowed["weekdays"]:
            problems.append(f"ungrounded_weekday:{wd.lower()}")
    for surname in _DOCTOR_RE.findall(reply):
        if surname.lower() not in allowed["names"]:
            problems.append(f"ungrounded_doctor:{surname}")
    for ref in _REF_RE.findall(reply):
        if ref not in allowed["refs"]:
            problems.append(f"ungrounded_reference:{ref}")
    return list(dict.fromkeys(problems))


def question_violations(reply: str, action: str, facts: dict) -> list[str]:
    """For a request for missing details, the reply must ask for the first missing item
    and not for a patient detail that comes later: asking for the phone number while the
    name is still needed leaves the user answering the wrong question."""
    if action != "ask_missing_slot":
        return []
    missing = facts.get("missing") or []
    if not missing:
        return []
    first = missing[0]
    problems = []
    if first in _ASKS_FOR and not _ASKS_FOR[first].search(reply):
        problems.append(f"question_not_asked:{first}")
    for later in missing[1:]:
        if later in ("patient_name", "phone") and _ASKS_FOR[later].search(reply):
            problems.append(f"asked_out_of_order:{later}")
    return problems
