"""Dialogue state: everything the assistant remembers about one conversation.

The NLU reports only what was said in ONE turn (a delta). This module owns the
merged picture across turns: which booking details we already have, what we are
waiting for, what we offered, and what has been booked.

    IDLE ──book──► COLLECTING ──all slots──► AWAITING_CONFIRMATION ──yes──► BOOKED
                       ▲   │                     │  ▲         │
                       │   └──slot taken──► CHOOSING_ALTERNATIVE
                       └─────────── "no" / correction ───────┘
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field

from clinic_assistant.schemas import Action, ConversationContext, Intent, Slots, Turn

MAX_HISTORY = 20          # turns kept in memory / persisted
BOOKING_FIELDS = ("doctor", "specialty", "service", "date", "time")


class Phase(str, Enum):
    IDLE = "idle"
    COLLECTING = "collecting"                       # asking for missing details
    AWAITING_CONFIRMATION = "awaiting_confirmation"  # read back, waiting for yes/no
    CHOOSING_ALTERNATIVE = "choosing_alternative"    # requested slot taken, options offered
    BOOKED = "booked"


class BookingSlots(BaseModel):
    """The merged booking-in-progress (not a per-turn delta)."""

    doctor: Optional[str] = None
    specialty: Optional[str] = None
    service: Optional[str] = None
    date: Optional[str] = None      # ISO
    time: Optional[str] = None      # HH:MM

    def missing(self) -> list[str]:
        """Required slots still empty, in the order we ask for them."""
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
        """Facts shape used by the renderer: {doctor, specialty, date, time} (+service)."""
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
    status: str = "confirmed"       # confirmed | cancelled (rescheduled)


class DialogueState(BaseModel):
    session_id: str
    phase: Phase = Phase.IDLE
    slots: BookingSlots = Field(default_factory=BookingSlots)
    pending_slot: Optional[str] = None                 # what the last question asked for
    # True when the backend picked the doctor for a specialty request ("a cardiologist"),
    # so availability may move to another doctor of that specialty.
    auto_doctor: bool = False
    alternatives: list[dict[str, Any]] = Field(default_factory=list)
    reschedule_of: Optional[str] = None                # booking id being changed
    bookings: list[Booking] = Field(default_factory=list)
    history: list[Turn] = Field(default_factory=list)
    last_intent: Optional[Intent] = None
    last_action: Optional[Action] = None
    turn_count: int = 0
    clarify_streak: int = 0                            # consecutive "didn't understand"
    updated_at: str = ""

    # ------------------------------------------------------------------
    def pending_action(self) -> Optional[str]:
        """The string the NLU contract expects in ConversationContext.pending_action."""
        if self.phase == Phase.AWAITING_CONFIRMATION:
            return "awaiting_confirmation"
        if self.phase == Phase.CHOOSING_ALTERNATIVE:
            return "awaiting_choice"
        if self.pending_slot:
            return f"awaiting_slot:{self.pending_slot}"
        return None

    def to_context(self, today: Optional[str]) -> ConversationContext:
        """Read-only slice handed to the NLU before each parse."""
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
        """Forget the booking in progress (keeps history and past bookings)."""
        self.phase = Phase.IDLE
        self.slots = BookingSlots()
        self.pending_slot = None
        self.auto_doctor = False
        self.alternatives = []
        self.reschedule_of = None

    def touch(self) -> None:
        self.updated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
