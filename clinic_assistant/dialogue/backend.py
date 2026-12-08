"""Backend contract the dialogue manager depends on: directory, hours, availability, booking."""
from __future__ import annotations

from typing import Any, Optional, Protocol

from pydantic import BaseModel, Field


class Availability(BaseModel):
    """Result of a slot check. `reason` is set when unavailable: already_booked,
    doctor_not_working, clinic_closed, outside_hours or no_doctor_for_specialty."""

    available: bool
    doctor: Optional[str] = None
    specialty: Optional[str] = None
    reason: Optional[str] = None
    alternatives: list[dict[str, Any]] = Field(default_factory=list)


class SlotTaken(Exception):
    """Raised by `book()` when the slot was taken after it was checked."""


class ClinicBackend(Protocol):
    """Implemented by the real backend; `backend_stub.DirectoryBackend` is the reference."""

    def clinic_name(self) -> str: ...

    def specialty_of(self, doctor: str) -> Optional[str]: ...

    def directory(self, doctor: Optional[str] = None, specialty: Optional[str] = None,
                  service: Optional[str] = None) -> list[dict[str, Any]]:
        """Entries [{name, specialty, days}] or [{service}]; [] when nothing matches."""
        ...

    def hours(self, weekday: str) -> Optional[str]:
        """'HH:MM-HH:MM' for the weekday, or None when closed."""
        ...

    def check(self, doctor: Optional[str], specialty: Optional[str], date: str,
              time: str) -> Availability:
        """Slot availability; `doctor=None` means any doctor of `specialty`."""
        ...

    def book(self, doctor: str, date: str, time: str, session_id: str,
             service: Optional[str] = None, patient_name: Optional[str] = None,
             phone: Optional[str] = None) -> str:
        """Reserve the slot and return a booking reference; raise SlotTaken if no longer free."""
        ...

    def cancel(self, booking_id: str) -> bool:
        """Release a booking; False if the reference is unknown."""
        ...
