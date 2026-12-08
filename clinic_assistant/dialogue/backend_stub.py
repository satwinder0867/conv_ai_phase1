"""STUB backend so the dialogue manager runs end to end before Member 3's module lands.

Member 3: replace this with the real backend (database, scheduling rules) by
implementing `backend.ClinicBackend`. Keep the method signatures.

Rules used here (deliberately simple and deterministic, so tests are stable):
* 30-minute slots inside the clinic's opening hours for that weekday.
* A doctor is available only on the weekdays listed in the directory.
* `SEED_BUSY` marks some recurring slots as already taken, so the
  "slot unavailable -> offer alternatives" path can be demonstrated.
* Bookings are kept in memory (lost on restart).
"""
from __future__ import annotations

import itertools
import json
from datetime import date as Date, timedelta
from pathlib import Path
from typing import Any, Optional

from clinic_assistant.dialogue.backend import Availability, SlotTaken
from clinic_assistant.nlu.dates import WEEKDAYS

SLOT_MINUTES = 30
MAX_ALTERNATIVES = 3
SEARCH_DAYS = 14
# (doctor, weekday, time) that are always taken - demo data.
SEED_BUSY = {
    ("Dr. Anita Rao", "friday", "10:00"),
    ("Dr. Anita Rao", "friday", "10:30"),
    ("Dr. John Dsouza", "tuesday", "11:00"),
}


def _mins(hhmm: str) -> int:
    return int(hhmm[:2]) * 60 + int(hhmm[3:])


def _hhmm(m: int) -> str:
    return f"{m // 60:02d}:{m % 60:02d}"


class DirectoryBackend:
    def __init__(self, directory_path: Path, seed_busy=SEED_BUSY):
        data = json.loads(Path(directory_path).read_text(encoding="utf-8"))
        self._clinic = data.get("clinic", {})
        self._doctors = {d["name"]: d for d in data.get("doctors", [])}
        self._services = [s["name"] for s in data.get("services", [])]
        self._seed_busy = set(seed_busy)
        self._booked: dict[tuple[str, str, str], str] = {}     # (doctor, date, time) -> id
        self._bookings: dict[str, tuple[str, str, str]] = {}
        self._ids = itertools.count(1001)

    # ---------------------------------------------------------------- facts
    def clinic_name(self) -> str:
        return self._clinic.get("name", "our clinic")

    def specialty_of(self, doctor: str) -> Optional[str]:
        d = self._doctors.get(doctor)
        return d["specialty"] if d else None

    def directory(self, doctor=None, specialty=None, service=None) -> list[dict[str, Any]]:
        if service:
            return [{"service": service}] if service in self._services else []
        docs = list(self._doctors.values())
        if doctor:
            docs = [d for d in docs if d["name"] == doctor]
        elif specialty:
            docs = [d for d in docs if d["specialty"] == specialty]
        return [{"name": d["name"], "specialty": d["specialty"], "days": list(d["days"])}
                for d in docs]

    def hours(self, weekday: str) -> Optional[str]:
        return (self._clinic.get("hours") or {}).get(weekday)

    # --------------------------------------------------------- availability
    def _free(self, doctor: str, iso: str, time: str) -> Optional[str]:
        """None if the slot is free, else the reason it is not."""
        day = Date.fromisoformat(iso)
        wd = WEEKDAYS[day.weekday()]
        hours = self.hours(wd)
        if not hours:
            return "clinic_closed"
        open_, close = (_mins(x) for x in hours.split("-"))
        t = _mins(time)
        if t < open_ or t + SLOT_MINUTES > close or t % SLOT_MINUTES:
            return "outside_hours"
        if wd not in self._doctors[doctor]["days"]:
            return "doctor_not_working"
        if (doctor, wd, time) in self._seed_busy or (doctor, iso, time) in self._booked:
            return "already_booked"
        return None

    def _day_slots(self, iso: str) -> list[str]:
        hours = self.hours(WEEKDAYS[Date.fromisoformat(iso).weekday()])
        if not hours:
            return []
        open_, close = (_mins(x) for x in hours.split("-"))
        return [_hhmm(m) for m in range(open_, close - SLOT_MINUTES + 1, SLOT_MINUTES)]

    def _candidates(self, doctor, specialty) -> list[str]:
        if doctor:
            return [doctor] if doctor in self._doctors else []
        return [n for n, d in self._doctors.items() if d["specialty"] == specialty]

    def check(self, doctor, specialty, date, time) -> Availability:
        cands = self._candidates(doctor, specialty)
        if not cands:
            return Availability(available=False, reason="no_doctor_for_specialty")
        reasons = []
        for name in cands:
            why = self._free(name, date, time)
            if why is None:
                return Availability(available=True, doctor=name, specialty=self.specialty_of(name))
            reasons.append(why)
        # Report the most informative reason (closed day beats a single busy doctor).
        order = ["clinic_closed", "outside_hours", "doctor_not_working", "already_booked"]
        reason = min(reasons, key=order.index)
        return Availability(available=False, doctor=doctor, specialty=specialty, reason=reason,
                            alternatives=self._alternatives(cands, date, time))

    def _alternatives(self, cands: list[str], iso: str, time: str) -> list[dict[str, Any]]:
        """Nearest free times the same day, then the same time on later days."""
        out: list[dict[str, Any]] = []
        want = _mins(time)
        same_day = sorted(self._day_slots(iso), key=lambda s: (abs(_mins(s) - want), s))
        for slot in same_day:
            for name in cands:
                if self._free(name, iso, slot) is None:
                    out.append({"doctor": name, "date": iso, "time": slot})
                    break
            if len(out) >= 2:
                break
        day = Date.fromisoformat(iso)
        for i in range(1, SEARCH_DAYS + 1):
            if len(out) >= MAX_ALTERNATIVES:
                break
            d = (day + timedelta(days=i)).isoformat()
            slots = sorted(self._day_slots(d), key=lambda s: (abs(_mins(s) - want), s))
            found = next(({"doctor": n, "date": d, "time": s} for s in slots for n in cands
                          if self._free(n, d, s) is None), None)
            if found:
                out.append(found)
        return out[:MAX_ALTERNATIVES]

    # -------------------------------------------------------------- booking
    def book(self, doctor, date, time, session_id, service=None) -> str:
        if doctor not in self._doctors or self._free(doctor, date, time) is not None:
            raise SlotTaken(f"{doctor} {date} {time}")
        booking_id = f"CC-{next(self._ids)}"
        self._booked[(doctor, date, time)] = booking_id
        self._bookings[booking_id] = (doctor, date, time)
        return booking_id

    def cancel(self, booking_id: str) -> bool:
        key = self._bookings.pop(booking_id, None)
        if key is None:
            return False
        self._booked.pop(key, None)
        return True
