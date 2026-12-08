from __future__ import annotations

from typing import Any, Optional, Protocol

from pydantic import BaseModel, Field


class Availability(BaseModel):
    available: bool
    doctor: Optional[str] = None
    specialty: Optional[str] = None
    reason: Optional[str] = None
    alternatives: list[dict[str, Any]] = Field(default_factory=list)


class SlotTaken(Exception):
    pass


class ClinicBackend(Protocol):
    def clinic_name(self) -> str: ...

    def specialty_of(self, doctor: str) -> Optional[str]: ...

    def directory(self, doctor: Optional[str] = None, specialty: Optional[str] = None,
                  service: Optional[str] = None) -> list[dict[str, Any]]:
        ...

    def hours(self, weekday: str) -> Optional[str]:
        ...

    def check(self, doctor: Optional[str], specialty: Optional[str], date: str,
              time: str) -> Availability: ...

    def book(self, doctor: str, date: str, time: str, session_id: str,
             service: Optional[str] = None) -> str:
        ...

    def cancel(self, booking_id: str) -> bool: ...
