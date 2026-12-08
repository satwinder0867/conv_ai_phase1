"""What the dialogue manager needs from the backend (Member 3).

The dialogue manager never reads clinic data or decides availability itself; it
calls this interface. `backend_stub.DirectoryBackend` implements it well enough
to run and test the conversation flow; Member 3's real backend replaces it by
implementing the same methods (no change to the dialogue code needed).
"""
from __future__ import annotations

from typing import Any, Optional, Protocol

from pydantic import BaseModel, Field


class Availability(BaseModel):
    available: bool
    doctor: Optional[str] = None          # the doctor who would take the slot
    specialty: Optional[str] = None
    # Machine-readable reason when unavailable:
    # already_booked | doctor_not_working | clinic_closed | outside_hours | no_doctor_for_specialty
    reason: Optional[str] = None
    alternatives: list[dict[str, Any]] = Field(default_factory=list)  # [{doctor, date, time}]


class SlotTaken(Exception):
    """book() lost a race: the slot was taken between check and book."""


class ClinicBackend(Protocol):
    def clinic_name(self) -> str: ...

    def specialty_of(self, doctor: str) -> Optional[str]: ...

    def directory(self, doctor: Optional[str] = None, specialty: Optional[str] = None,
                  service: Optional[str] = None) -> list[dict[str, Any]]:
        """Entries [{name, specialty, days}] or [{service}]; [] when nothing matches."""
        ...

    def hours(self, weekday: str) -> Optional[str]:
        """'09:00-17:00', or None when closed."""
        ...

    def check(self, doctor: Optional[str], specialty: Optional[str], date: str,
              time: str) -> Availability: ...

    def book(self, doctor: str, date: str, time: str, session_id: str,
             service: Optional[str] = None) -> str:
        """Return a booking reference. Raise SlotTaken if no longer free."""
        ...

    def cancel(self, booking_id: str) -> bool: ...
