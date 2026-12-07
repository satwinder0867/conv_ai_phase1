"""Post-processing guardrail: never trust a parse until it is checked.

Runs on EVERY ParseResult, rules or LLM. It is what makes LLM output safe to
use: a hallucinated doctor, a malformed date or an impossible time is stripped
(and reported in `warnings`) before Member 2's dialogue manager sees it.
"""
from __future__ import annotations

import re
from datetime import date

from clinic_assistant.nlu.dates import WEEKDAYS
from clinic_assistant.nlu.entities import Gazetteer
from clinic_assistant.schemas import ParseResult

_HHMM = re.compile(r"^(\d{1,2}):(\d{2})$")
MAX_DAYS_AHEAD = 365


def validate(result: ParseResult, gaz: Gazetteer, today: date) -> ParseResult:
    s = result.slots
    warnings = list(result.warnings)

    # Canonicalise names against the directory. Unknown -> dropped + reported.
    if s.doctor is not None:
        canon = gaz.canonical_doctor(s.doctor)
        if canon is None:
            warnings.append(f"unknown_doctor:{s.doctor}")
        s.doctor = canon
    if s.specialty is not None:
        canon = gaz.canonical_specialty(s.specialty)
        if canon is None:
            warnings.append(f"unknown_specialty:{s.specialty}")
        s.specialty = canon
    if s.service is not None:
        canon = gaz.canonical_service(s.service)
        if canon is None:
            warnings.append(f"unknown_service:{s.service}")
        s.service = canon

    # Dates: must be real ISO dates; past/too-far dates are kept but flagged.
    if s.date is not None:
        try:
            d = date.fromisoformat(s.date)
        except ValueError:
            warnings.append(f"invalid_date:{s.date}")
            s.date = None
        else:
            if d < today:
                warnings.append(f"date_in_past:{s.date}")
            elif (d - today).days > MAX_DAYS_AHEAD:
                warnings.append(f"date_too_far:{s.date}")

    # Times: "HH:MM", 00:00-23:59.
    if s.time is not None:
        m = _HHMM.match(s.time.strip())
        if m and int(m[1]) < 24 and int(m[2]) < 60:
            s.time = f"{int(m[1]):02d}:{m[2]}"
        else:
            warnings.append(f"invalid_time:{s.time}")
            s.time = None

    if s.weekday is not None:
        wd = s.weekday.strip().lower().rstrip("s")
        if wd in WEEKDAYS:
            s.weekday = wd
        else:
            warnings.append(f"invalid_weekday:{s.weekday}")
            s.weekday = None

    # Cross-check: the named doctor must belong to the named specialty.
    if s.doctor and s.specialty and gaz.doctors.get(s.doctor) != s.specialty:
        warnings.append(f"doctor_specialty_mismatch:{s.doctor}|{s.specialty}")

    result.warnings = list(dict.fromkeys(warnings))  # de-duplicate, keep order
    return result
