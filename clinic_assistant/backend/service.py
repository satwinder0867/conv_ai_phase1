"""The clinic backend used by the dialogue manager: implements `dialogue.backend.ClinicBackend`."""
from __future__ import annotations

import logging
from datetime import date as Date, timedelta
from pathlib import Path
from typing import Any, Optional, Union

from clinic_assistant.backend import retrieval
from clinic_assistant.backend.directory import Directory
from clinic_assistant.backend.store import BookingStore
from clinic_assistant.backend.validate import (
    SLOT_MINUTES, InvalidRequest, booking_number, check_phone, check_time, parse_date,
)
from clinic_assistant.dialogue.backend import Availability, SlotTaken
from clinic_assistant.nlu.dates import WEEKDAYS

log = logging.getLogger(__name__)

MAX_ALTERNATIVES = 3
SEARCH_DAYS = 14
# Most general first: with several candidate doctors, this reason is reported.
_REASON_ORDER = ["clinic_closed", "outside_hours", "doctor_not_working", "already_booked"]


def _hhmm(m: int) -> str:
    return f"{m // 60:02d}:{m % 60:02d}"


def _span(hours: str) -> tuple[int, int]:
    open_, close = hours.split("-")
    return check_time(open_), check_time(close)


class ClinicDB:
    """Directory + 30-minute slot availability + SQLite bookings.

    `today` (ISO date) pins the date used to reject past requests; default is the real date.
    `seed_busy` overrides the recurring taken slots listed under `seed_busy` in the JSON.
    """

    def __init__(self, directory_path: Path, db_path: Union[str, Path] = ":memory:",
                 today: Optional[str] = None, seed_busy=None):
        self.dir = Directory(directory_path)
        self.store = BookingStore(db_path)
        self._today = Date.fromisoformat(today) if today else None
        self._seed_busy = set(seed_busy) if seed_busy is not None else self.dir.seed_busy
        self._index = retrieval.build_index(self.dir)

    def today(self) -> Date:
        return self._today or Date.today()

    # -- directory -------------------------------------------------------
    def clinic_name(self) -> str:
        return self.dir.clinic_name()

    def specialty_of(self, doctor: str) -> Optional[str]:
        return self.dir.specialty_of(doctor)

    def directory(self, doctor=None, specialty=None, service=None) -> list[dict[str, Any]]:
        return self.dir.lookup(doctor=doctor, specialty=specialty, service=service)

    def hours(self, weekday: str) -> Optional[str]:
        return self.dir.hours(weekday)

    def services(self) -> list[str]:
        return [s["name"] for s in self.dir.services]

    def search(self, query: str, k: int = 3) -> list[dict[str, Any]]:
        """Free-text lookup over the directory and FAQ: [{text, source, score}]."""
        return retrieval.search(self._index, query, k)

    # -- availability ----------------------------------------------------
    def _day_slots(self, day: Date) -> list[str]:
        hours = self.hours(WEEKDAYS[day.weekday()])
        if not hours:
            return []
        open_, close = _span(hours)
        return [_hhmm(m) for m in range(open_, close - SLOT_MINUTES + 1, SLOT_MINUTES)]

    def _why_not(self, doctor: str, day: Date, time: str) -> Optional[str]:
        """None if the doctor can take the slot, else the reason they cannot."""
        wd = WEEKDAYS[day.weekday()]
        hours = self.hours(wd)
        if not hours:
            return "clinic_closed"
        open_, close = _span(hours)
        t = check_time(time)
        if t < open_ or t + SLOT_MINUTES > close or t % SLOT_MINUTES:
            return "outside_hours"
        if not self.dir.works_on(doctor, wd):
            return "doctor_not_working"
        if (doctor, wd, time) in self._seed_busy or \
                self.store.is_booked(doctor, day.isoformat(), time):
            return "already_booked"
        return None

    def _candidates(self, doctor: Optional[str], specialty: Optional[str]) -> list[str]:
        if doctor:
            return [doctor] if doctor in self.dir.doctors else []
        return self.dir.doctors_in(specialty)

    def check(self, doctor, specialty, date, time) -> Availability:
        """Availability of a slot; `doctor=None` accepts any doctor of `specialty`."""
        day = parse_date(date, self.today())
        check_time(time)
        cands = self._candidates(doctor, specialty)
        if not cands:
            return Availability(available=False, reason="no_doctor_for_specialty")
        reasons = []
        for name in cands:
            why = self._why_not(name, day, time)
            if why is None:
                return Availability(available=True, doctor=name, specialty=self.specialty_of(name))
            reasons.append(why)
        return Availability(available=False, doctor=doctor, specialty=specialty,
                            reason=min(reasons, key=_REASON_ORDER.index),
                            alternatives=self.find_alternatives(cands, day, time))

    def find_alternatives(self, cands: list[str], day: Date, time: str) -> list[dict[str, Any]]:
        """Up to two nearest free times on the same day, then the closest free slot on later days."""
        out: list[dict[str, Any]] = []
        want = check_time(time)

        def nearest(d: Date) -> list[str]:
            return sorted(self._day_slots(d), key=lambda s: (abs(check_time(s) - want), s))

        for slot in nearest(day):
            name = next((n for n in cands if self._why_not(n, day, slot) is None), None)
            if name:
                out.append({"doctor": name, "date": day.isoformat(), "time": slot})
            if len(out) >= 2:
                break
        for i in range(1, SEARCH_DAYS + 1):
            if len(out) >= MAX_ALTERNATIVES:
                break
            d = day + timedelta(days=i)
            found = next(({"doctor": n, "date": d.isoformat(), "time": s}
                          for s in nearest(d) for n in cands if self._why_not(n, d, s) is None), None)
            if found:
                out.append(found)
        return out[:MAX_ALTERNATIVES]

    # -- booking ---------------------------------------------------------
    def book(self, doctor, date, time, session_id, service=None, patient_name=None,
             phone=None) -> str:
        """Reserve the slot and return 'CC-<n>'; raises SlotTaken if it is not free."""
        if doctor not in self.dir.doctors:
            raise InvalidRequest(f"unknown_doctor:{doctor!r}")
        day = parse_date(date, self.today())
        check_time(time, on_grid=True)
        check_phone(phone)
        if self._why_not(doctor, day, time) is not None:
            raise SlotTaken(f"{doctor} {date} {time}")
        number = self.store.insert(doctor, date, time, session_id, service, patient_name, phone)
        if number is None:  # lost a race with another session
            raise SlotTaken(f"{doctor} {date} {time}")
        log.info("booked CC-%s: %s %s %s", number, doctor, date, time)
        return f"CC-{number}"

    def cancel(self, booking_id: str) -> bool:
        """Release a booking. False for an unknown or already cancelled reference."""
        number = booking_number(booking_id)
        ok = number is not None and self.store.cancel(number)
        if ok:
            log.info("cancelled %s", booking_id)
        return ok

    def bookings(self, session_id: Optional[str] = None) -> list[dict[str, Any]]:
        """Active bookings (phone masked), optionally for one session."""
        return self.store.list(session_id)
