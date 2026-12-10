"""Per-session dialogue state: the merged booking, the conversation phase and history."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field

from clinic_assistant.schemas import Action, ConversationContext, Intent, Slots, Turn

MAX_HISTORY = 20
BOOKING_FIELDS = ("doctor", "specialty", "service", "date", "time")
PATIENT_FIELDS = ("patient_name", "phone")


def mask_phone(phone: Optional[str]) -> Optional[str]:
    """Hide all but the last four digits, e.g. '******3210'."""
    if not phone:
        return phone
    return "*" * (len(phone) - 4) + phone[-4:]


class Phase(str, Enum):
    """Where the booking flow currently stands."""

    IDLE = "idle"
    COLLECTING = "collecting"
    AWAITING_CONFIRMATION = "awaiting_confirmation"
    CHOOSING_ALTERNATIVE = "choosing_alternative"
    BOOKED = "booked"
    AWAITING_CANCEL_CONFIRMATION = "awaiting_cancel_confirmation"
    CHOOSING_BOOKING = "choosing_booking"


class BookingSlots(BaseModel):
    """Booking details accumulated across turns (unlike `Slots`, which is one turn's delta)."""

    doctor: Optional[str] = None
    specialty: Optional[str] = None
    service: Optional[str] = None
    date: Optional[str] = None
    time: Optional[str] = None
    patient_name: Optional[str] = None
    phone: Optional[str] = None

    def missing(self) -> list[str]:
        """Appointment slots still empty, in the order they should be asked for."""
        out = []
        if not (self.doctor or self.specialty):
            out.append("doctor")
        if not self.date:
            out.append("date")
        if not self.time:
            out.append("time")
        return out

    def missing_patient(self) -> list[str]:
        """Patient details still empty; asked only once the slot is known to be free."""
        return [f for f in PATIENT_FIELDS if not getattr(self, f)]

    def is_empty(self) -> bool:
        """True when no appointment detail has been collected yet."""
        return not any(getattr(self, f) for f in BOOKING_FIELDS)

    def public(self) -> dict[str, Any]:
        """Slots in the shape the renderer's `facts` expect; the phone number is masked."""
        d = {"doctor": self.doctor, "specialty": self.specialty,
             "date": self.date, "time": self.time}
        if self.service:
            d["service"] = self.service
        if self.patient_name:
            d["patient_name"] = self.patient_name
        if self.phone:
            d["phone"] = mask_phone(self.phone)
        return d

    def as_slots(self) -> Slots:
        """Convert to the NLU contract type (patient details are not shared with the NLU)."""
        return Slots(**self.model_dump(include=set(BOOKING_FIELDS)))


class Booking(BaseModel):
    """A booking made in this session. `status` is confirmed, cancelled or rescheduled."""

    booking_id: str
    doctor: str
    specialty: Optional[str] = None
    service: Optional[str] = None
    date: str
    time: str
    patient_name: Optional[str] = None
    phone: Optional[str] = None
    status: str = "confirmed"

    def summary(self) -> dict[str, Any]:
        """Facts describing the booking for the renderer (no patient details)."""
        return {"booking_id": self.booking_id, "doctor": self.doctor, "specialty": self.specialty,
                "date": self.date, "time": self.time}


class DialogueState(BaseModel):
    """Everything remembered about one conversation. Serialised as JSON by the session store."""

    session_id: str
    phase: Phase = Phase.IDLE
    slots: BookingSlots = Field(default_factory=BookingSlots)
    pending_slot: Optional[str] = None
    # True when the backend chose the doctor for a specialty request, so a later
    # change may move the booking to another doctor of the same specialty.
    auto_doctor: bool = False
    alternatives: list[dict[str, Any]] = Field(default_factory=list)
    reschedule_of: Optional[str] = None
    cancel_target: Optional[str] = None
    cancel_options: list[str] = Field(default_factory=list)
    # The one doctor named by the last directory answer, offered to a booking that follows.
    directory_doctor: Optional[str] = None
    bookings: list[Booking] = Field(default_factory=list)
    history: list[Turn] = Field(default_factory=list)
    last_intent: Optional[Intent] = None
    last_action: Optional[Action] = None
    turn_count: int = 0
    clarify_streak: int = 0
    updated_at: str = ""

    def pending_action(self) -> Optional[str]:
        """What the assistant is waiting for, encoded as the NLU contract expects."""
        if self.phase in (Phase.AWAITING_CONFIRMATION, Phase.AWAITING_CANCEL_CONFIRMATION):
            return "awaiting_confirmation"
        if self.phase in (Phase.CHOOSING_ALTERNATIVE, Phase.CHOOSING_BOOKING):
            return "awaiting_choice"
        if self.pending_slot:
            return f"awaiting_slot:{self.pending_slot}"
        return None

    def to_context(self, today: Optional[str]) -> ConversationContext:
        """Read-only view of the state passed to the NLU for context-dependent parsing."""
        return ConversationContext(
            history=list(self.history),
            current_slots=self.slots.as_slots(),
            last_intent=self.last_intent,
            pending_action=self.pending_action(),
            today=today,
        )

    def add_turn(self, role: str, text: str) -> None:
        """Append a turn, keeping only the last MAX_HISTORY turns."""
        self.history.append(Turn(role=role, text=text))
        if len(self.history) > MAX_HISTORY:
            self.history = self.history[-MAX_HISTORY:]

    def active_booking(self) -> Optional[Booking]:
        """Most recent booking that is still confirmed."""
        active = self.active_bookings()
        return active[-1] if active else None

    def active_bookings(self) -> list[Booking]:
        """Bookings still confirmed, oldest first."""
        return [b for b in self.bookings if b.status == "confirmed"]

    def find_booking(self, booking_id: str) -> Optional[Booking]:
        """Booking with this reference, whatever its status."""
        return next((b for b in self.bookings if b.booking_id == booking_id), None)

    def settle(self) -> None:
        """Return to the resting phase: BOOKED if any booking is active, else IDLE."""
        self.phase = Phase.BOOKED if self.active_bookings() else Phase.IDLE

    def reset_flow(self) -> None:
        """Abandon the booking in progress. History, past bookings and the patient's
        name and phone are kept, so a second booking does not ask for them again."""
        self.phase = Phase.IDLE
        self.slots = BookingSlots(patient_name=self.slots.patient_name, phone=self.slots.phone)
        self.pending_slot = None
        self.auto_doctor = False
        self.alternatives = []
        self.reschedule_of = None
        self.cancel_target = None
        self.cancel_options = []

    def redacted(self) -> dict[str, Any]:
        """State as a dict with phone numbers masked, for display and debugging."""
        d = self.model_dump(exclude={"history"})
        d["slots"]["phone"] = mask_phone(d["slots"]["phone"])
        for b in d["bookings"]:
            b["phone"] = mask_phone(b["phone"])
        return d

    def touch(self) -> None:
        """Stamp the last-update time (UTC)."""
        self.updated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
