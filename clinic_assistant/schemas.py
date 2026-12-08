"""Shared data contracts between the four modules.

This file is the *interface* of the whole project:

* Member 1 (NLU/LLM)      produces `ParseResult` and consumes `RenderRequest`.
* Member 2 (dialogue)     consumes `ParseResult`, produces `RenderRequest`,
                          and fills in `ConversationContext`.
* Member 3 (backend)      supplies the facts that go into `RenderRequest.facts`.
* Member 4 (API/UI)       passes text in and `RenderResult.text` out.

Change these models only after telling the other members.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class Intent(str, Enum):
    GREETING = "greeting"
    ASK_DIRECTORY = "ask_directory"      # doctors, specialties, services
    ASK_HOURS = "ask_hours"              # clinic opening hours
    BOOK_APPOINTMENT = "book_appointment"
    MODIFY_BOOKING = "modify_booking"    # a correction: "actually make it Friday"
    CONFIRM = "confirm"                  # "yes"
    DENY = "deny"                        # "no"
    OUT_OF_SCOPE = "out_of_scope"        # medical advice, off-topic
    EMERGENCY = "emergency"              # urgent symptoms -> redirect, never chat
    UNKNOWN = "unknown"


class Slots(BaseModel):
    """Values found in ONE user turn (a delta, not the merged state).

    Member 2 merges these into the running dialogue state. Unknown = None.
    Formats are fixed: dates are ISO `YYYY-MM-DD`, times are 24h `HH:MM`.
    """

    doctor: Optional[str] = None      # canonical directory name, e.g. "Dr. Anita Rao"
    specialty: Optional[str] = None   # canonical, e.g. "Cardiology"
    service: Optional[str] = None     # canonical, e.g. "ECG"
    date: Optional[str] = None        # ISO date
    time: Optional[str] = None        # "HH:MM"
    weekday: Optional[str] = None     # "saturday" - for recurring questions (hours)

    def filled(self) -> dict[str, str]:
        return {k: v for k, v in self.model_dump().items() if v is not None}


class ParseResult(BaseModel):
    """Output of the NLU stage for one user utterance."""

    intent: Intent = Intent.UNKNOWN
    slots: Slots = Field(default_factory=Slots)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    needs_clarification: bool = False
    clarification_reason: Optional[str] = None
    # Machine-readable problems, e.g. "date_in_past", "unknown_doctor:rau".
    warnings: list[str] = Field(default_factory=list)
    # Which path produced this: rules | llm | hybrid | fallback.
    source: Literal["rules", "llm", "hybrid", "fallback"] = "rules"
    latency_ms: float = 0.0
    raw_text: str = ""


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    text: str


class ConversationContext(BaseModel):
    """What the NLU is allowed to know about the conversation so far.

    Member 2 owns the real dialogue state; this is the read-only slice the NLU
    needs to resolve things like "make it Friday" or "and on Saturdays?".
    """

    history: list[Turn] = Field(default_factory=list)
    current_slots: Slots = Field(default_factory=Slots)
    last_intent: Optional[Intent] = None
    # e.g. "awaiting_confirmation", "awaiting_slot:date". None when idle.
    pending_action: Optional[str] = None
    # Reference date for relative expressions. None => use the real today.
    today: Optional[str] = None  # ISO date


class Action(str, Enum):
    """What the dialogue manager decided to say. The renderer only phrases it."""

    GREET = "greet"
    ANSWER_DIRECTORY = "answer_directory"
    ANSWER_HOURS = "answer_hours"
    ASK_MISSING_SLOT = "ask_missing_slot"
    CONFIRM_BOOKING = "confirm_booking"
    BOOKING_CONFIRMED = "booking_confirmed"
    OFFER_ALTERNATIVES = "offer_alternatives"
    SLOT_UNAVAILABLE = "slot_unavailable"
    CORRECTION_APPLIED = "correction_applied"
    ASK_WHAT_TO_CHANGE = "ask_what_to_change"
    SUGGEST_TIMES = "suggest_times"
    CONFIRM_CANCEL = "confirm_cancel"
    BOOKING_CANCELLED = "booking_cancelled"
    CANCEL_ABORTED = "cancel_aborted"
    CHOOSE_BOOKING = "choose_booking"
    NO_BOOKING = "no_booking"
    FLOW_ABANDONED = "flow_abandoned"
    INVALID_INPUT = "invalid_input"
    OUT_OF_SCOPE = "out_of_scope"
    EMERGENCY_REDIRECT = "emergency_redirect"
    CLARIFY = "clarify"
    ERROR = "error"


class RenderRequest(BaseModel):
    action: Action
    # Facts are the ONLY things the reply may state. See docs/interfaces.md.
    facts: dict[str, Any] = Field(default_factory=dict)
    # The user's last message, so the tone can match. Optional.
    user_text: Optional[str] = None


class RenderResult(BaseModel):
    text: str
    used_llm: bool = False
    # False when the LLM reply was rejected and a template was used instead.
    grounded: bool = True
    warnings: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
