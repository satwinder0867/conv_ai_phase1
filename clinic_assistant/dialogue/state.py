from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field

from clinic_assistant.schemas import Action, ConversationContext, Intent, Slots, Turn

MAX_HISTORY = 20
BOOKING_FIELDS = ("doctor", "specialty", "service", "date", "time")


class Phase(str, Enum):
    IDLE = "idle"
    COLLECTING = "collecting"
    AWAITING_CONFIRMATION = "awaiting_confirmation"
    CHOOSING_ALTERNATIVE = "choosing_alternative"
    BOOKED = "booked"


class BookingSlots(BaseModel):
    doctor: Optional[str] = None
    specialty: Optional[str] = None
    service: Optional[str] = None
    date: Optional[str] = None
    time: Optional[str] = None

    def missing(self) -> list[str]:
        out = []
        if not (self.doctor or self.specialty):
            out.append("doctor")
        if not self.date:
            out.append("date")
        if not self.time:
            out.append("time")
        return out

    def is_empty(self) -> bool:
        return not any(getattr(self, f) for f in BOOKING_FIELDS)

    def public(self) -> dict[str, Any]:
        d = {"doctor": self.doctor, "specialty": self.specialty,
             "date": self.date, "time": self.time}
        if self.service:
            d["service"] = self.service
        return d

    def as_slots(self) -> Slots:
        return Slots(**self.model_dump())


class Booking(BaseModel):
    booking_id: str
    doctor: str
    specialty: Optional[str] = None
    service: Optional[str] = None
    date: str
    time: str
    status: str = "confirmed"


class DialogueState(BaseModel):
    session_id: str
    phase: Phase = Phase.IDLE
    slots: BookingSlots = Field(default_factory=BookingSlots)
    pending_slot: Optional[str] = None
    auto_doctor: bool = False
    alternatives: list[dict[str, Any]] = Field(default_factory=list)
    reschedule_of: Optional[str] = None
    bookings: list[Booking] = Field(default_factory=list)
    history: list[Turn] = Field(default_factory=list)
    last_intent: Optional[Intent] = None
    last_action: Optional[Action] = None
    turn_count: int = 0
    clarify_streak: int = 0
    updated_at: str = ""

    def pending_action(self) -> Optional[str]:
        if self.phase == Phase.AWAITING_CONFIRMATION:
            return "awaiting_confirmation"
        if self.phase == Phase.CHOOSING_ALTERNATIVE:
            return "awaiting_choice"
        if self.pending_slot:
            return f"awaiting_slot:{self.pending_slot}"
        return None

    def to_context(self, today: Optional[str]) -> ConversationContext:
        return ConversationContext(
            history=list(self.history),
            current_slots=self.slots.as_slots(),
            last_intent=self.last_intent,
            pending_action=self.pending_action(),
            today=today,
        )

    def add_turn(self, role: str, text: str) -> None:
        self.history.append(Turn(role=role, text=text))
        if len(self.history) > MAX_HISTORY:
            self.history = self.history[-MAX_HISTORY:]

    def active_booking(self) -> Optional[Booking]:
        for b in reversed(self.bookings):
            if b.status == "confirmed":
                return b
        return None

    def reset_flow(self) -> None:
        self.phase = Phase.IDLE
        self.slots = BookingSlots()
        self.pending_slot = None
        self.auto_doctor = False
        self.alternatives = []
        self.reschedule_of = None

    def touch(self) -> None:
        self.updated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
