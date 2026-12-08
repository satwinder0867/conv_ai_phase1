"""In-memory stand-in for the clinic backend, built from the directory JSON.

Replace with the real backend by implementing `ClinicBackend`; the dialogue code does not change.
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
# Recurring slots treated as already taken, so the "unavailable" path can be demonstrated.
SEED_BUSY = {
    ("Dr. Anita Rao", "friday", "10:00"),
    ("Dr. Anita Rao", "friday", "10:30"),
    ("Dr. John Dsouza", "tuesday", "11:00"),
}


def _mins(hhmm: str) -> int:
    """'HH:MM' -> minutes since midnight."""
    return int(hhmm[:2]) * 60 + int(hhmm[3:])


def _hhmm(m: int) -> str:
    """Minutes since midnight -> 'HH:MM'."""
    return f"{m // 60:02d}:{m % 60:02d}"


class DirectoryBackend:
    """30-minute slots within clinic hours, on each doctor's working days. Bookings live in memory."""

    def __init__(self, directory_path: Path, seed_busy=SEED_BUSY):
        data = json.loads(Path(directory_path).read_text(encoding="utf-8"))
        self._clinic = data.get("clinic", {})
        self._doctors = {d["name"]: d for d in data.get("doctors", [])}
        self._services = [s["name"] for s in data.get("services", [])]
        self._seed_busy = set(seed_busy)
        self._booked: dict[tuple[str, str, str], str] = {}
        self._bookings: dict[str, tuple[str, str, str]] = {}
        self._patients: dict[str, tuple[Optional[str], Optional[str]]] = {}
        self._ids = itertools.count(1001)

    def clinic_name(self) -> str:
        """Display name of the clinic."""
        return self._clinic.get("name", "our clinic")

    def specialty_of(self, doctor: str) -> Optional[str]:
        """Specialty of a known doctor, else None."""
        d = self._doctors.get(doctor)
        return d["specialty"] if d else None

    def directory(self, doctor=None, specialty=None, service=None) -> list[dict[str, Any]]:
        """Directory entries filtered by service, doctor or specialty (all doctors if none given)."""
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
        """Opening hours 'HH:MM-HH:MM' for a weekday, or None when closed."""
        return (self._clinic.get("hours") or {}).get(weekday)

    def _free(self, doctor: str, iso: str, time: str) -> Optional[str]:
        """None if the doctor can take the slot, otherwise the reason they cannot."""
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
        """All slot start times for a date, empty when the clinic is closed."""
        hours = self.hours(WEEKDAYS[Date.fromisoformat(iso).weekday()])
        if not hours:
            return []
        open_, close = (_mins(x) for x in hours.split("-"))
        return [_hhmm(m) for m in range(open_, close - SLOT_MINUTES + 1, SLOT_MINUTES)]

    def _candidates(self, doctor, specialty) -> list[str]:
        """Doctors that may take the booking: the named one, or everyone in the specialty."""
        if doctor:
            return [doctor] if doctor in self._doctors else []
        return [n for n, d in self._doctors.items() if d["specialty"] == specialty]

    def check(self, doctor, specialty, date, time) -> Availability:
        """Availability of a slot; `doctor=None` accepts any doctor of `specialty`."""
        cands = self._candidates(doctor, specialty)
        if not cands:
            return Availability(available=False, reason="no_doctor_for_specialty")
        reasons = []
        for name in cands:
            why = self._free(name, date, time)
            if why is None:
                return Availability(available=True, doctor=name, specialty=self.specialty_of(name))
            reasons.append(why)
        # With several candidates, report the most general reason first.
        order = ["clinic_closed", "outside_hours", "doctor_not_working", "already_booked"]
        reason = min(reasons, key=order.index)
        return Availability(available=False, doctor=doctor, specialty=specialty, reason=reason,
                            alternatives=self._alternatives(cands, date, time))

    def _alternatives(self, cands: list[str], iso: str, time: str) -> list[dict[str, Any]]:
        """Up to two nearest free times on the same day, then the closest free slot on later days."""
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

    def book(self, doctor, date, time, session_id, service=None, patient_name=None,
             phone=None) -> str:
        """Reserve the slot and return a reference; raises SlotTaken if it is no longer free."""
        if doctor not in self._doctors or self._free(doctor, date, time) is not None:
            raise SlotTaken(f"{doctor} {date} {time}")
        booking_id = f"CC-{next(self._ids)}"
        self._booked[(doctor, date, time)] = booking_id
        self._bookings[booking_id] = (doctor, date, time)
        self._patients[booking_id] = (patient_name, phone)
        return booking_id

    def cancel(self, booking_id: str) -> bool:
        """Release a booking. Returns False for an unknown reference."""
        key = self._bookings.pop(booking_id, None)
        if key is None:
            return False
        self._booked.pop(key, None)
        self._patients.pop(booking_id, None)
        return True
