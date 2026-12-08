"""Dialogue policy: given the state and this turn's parse, decide what to do next.

This is the "brain" between understanding and speaking. It
  * merges the NLU's per-turn slot delta into the booking in progress (memory),
  * finds what is still missing and asks for it (slot filling),
  * applies corrections over earlier values (corrections),
  * rejects invalid input before it reaches the backend (guardrails),
  * calls the backend to check availability and book (tool calling),
and returns an `Action` + `facts`. It never writes reply text: the renderer
(Member 1) phrases the action using only the facts.

The policy is deterministic Python - no model call - so every decision can be
unit-tested and explained.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Optional

from clinic_assistant.dialogue.backend import ClinicBackend, SlotTaken
from clinic_assistant.dialogue.state import (
    BOOKING_FIELDS, Booking, BookingSlots, DialogueState, Phase,
)
from clinic_assistant.nlu import dates
from clinic_assistant.schemas import Action, Intent, ParseResult, Slots

log = logging.getLogger(__name__)

# NLU warnings that make the user's input unusable for a booking. Value = the slot
# we should ask for again.
BLOCKING_WARNINGS = {
    "unknown_doctor": "doctor",
    "unknown_specialty": "doctor",
    "unknown_service": "doctor",
    "date_in_past": "date",
    "date_too_far": "date",
    "invalid_date": "date",
    "invalid_time": "time",
}
# Picking an offered alternative by position: "the first one", "option 2", "3".
_ORDINALS = [
    (re.compile(r"\b(first|1st|option 1|earliest)\b|^\s*1\s*$", re.I), 0),
    (re.compile(r"\b(second|2nd|option 2)\b|^\s*2\s*$", re.I), 1),
    (re.compile(r"\b(third|3rd|option 3)\b|^\s*3\s*$", re.I), 2),
    (re.compile(r"\b(last|final|latest)\b", re.I), -1),
]


@dataclass
class Decision:
    action: Action
    facts: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)   # why - shown in debug / eval logs


def _blocking_problem(warnings: list[str]) -> Optional[tuple[str, str]]:
    for w in warnings:
        kind, _, detail = w.partition(":")
        if kind in BLOCKING_WARNINGS:
            return kind, detail
    return None


def _ordinal(text: str, n: int) -> Optional[int]:
    if n == 0:
        return None
    for pattern, idx in _ORDINALS:
        if pattern.search(text):
            idx = idx if idx >= 0 else n - 1
            return idx if idx < n else None
    return None


class DialoguePolicy:
    def __init__(self, backend: ClinicBackend):
        self.backend = backend

    # ================================================================ entry
    def decide(self, state: DialogueState, parse: ParseResult, today: date,
               text: str = "") -> Decision:
        text = text or parse.raw_text
        intent = parse.intent

        # 1. Safety: an emergency abandons whatever we were doing.
        if intent == Intent.EMERGENCY:
            state.reset_flow()
            return Decision(Action.EMERGENCY_REDIRECT, {}, ["emergency"])

        # 2. Choosing among offered alternatives by position ("the second one").
        if state.phase == Phase.CHOOSING_ALTERNATIVE and intent in (Intent.UNKNOWN, Intent.CONFIRM):
            idx = _ordinal(text, len(state.alternatives))
            if idx is None and intent == Intent.CONFIRM and len(state.alternatives) == 1:
                idx = 0
            if idx is not None:
                return self._choose(state, idx)

        # 3. The NLU could not parse it. If we just asked for a date/time, try to
        #    read the answer as exactly that (expected-slot biasing), else clarify.
        if parse.needs_clarification or intent == Intent.UNKNOWN:
            recovered = self._recover_slot_answer(state, text, today)
            if recovered is None:
                state.clarify_streak += 1
                return Decision(Action.CLARIFY, {},
                                [f"clarify:{parse.clarification_reason or 'unknown_intent'}"])
            slots, warnings = recovered
            # During a read-back a bare "10:30" is a correction; otherwise a slot answer.
            correction = state.phase in (Phase.AWAITING_CONFIRMATION, Phase.BOOKED)
            parse = parse.model_copy(update={
                "intent": Intent.MODIFY_BOOKING if correction else Intent.BOOK_APPOINTMENT,
                "slots": slots, "warnings": warnings, "needs_clarification": False})
            state.clarify_streak = 0
            d = self._task(state, parse, correction=correction)
            d.notes.insert(0, "recovered_slot_answer")
            return d
        state.clarify_streak = 0

        # 4. Dispatch on intent.
        if intent == Intent.GREETING:
            return Decision(Action.GREET, {"clinic_name": self.backend.clinic_name()})
        if intent == Intent.OUT_OF_SCOPE:
            return Decision(Action.OUT_OF_SCOPE, {})
        if intent == Intent.ASK_HOURS:
            return self._hours(parse, today)
        if intent == Intent.ASK_DIRECTORY:
            return self._directory(parse)
        if intent == Intent.CONFIRM:
            return self._confirm(state)
        if intent == Intent.DENY:
            return self._deny(state)
        if intent in (Intent.BOOK_APPOINTMENT, Intent.MODIFY_BOOKING):
            return self._task(state, parse, correction=intent == Intent.MODIFY_BOOKING)
        return Decision(Action.CLARIFY, {}, [f"unhandled_intent:{intent.value}"])

    # ======================================================= information
    def _hours(self, parse: ParseResult, today: date) -> Decision:
        s = parse.slots
        if s.weekday:
            wd = s.weekday
        elif s.date:
            wd = dates.WEEKDAYS[date.fromisoformat(s.date).weekday()]
        else:
            wd = dates.WEEKDAYS[today.weekday()]
        hours = self.backend.hours(wd)
        return Decision(Action.ANSWER_HOURS, {"weekday": wd, "hours": hours, "closed": hours is None})

    def _directory(self, parse: ParseResult) -> Decision:
        problem = _blocking_problem(parse.warnings)
        if problem and problem[0].startswith("unknown_"):
            return Decision(Action.INVALID_INPUT, {"problem": problem[0], "detail": problem[1]})
        s = parse.slots
        entries = self.backend.directory(doctor=s.doctor, specialty=s.specialty, service=s.service)
        return Decision(Action.ANSWER_DIRECTORY, {"entries": entries, "not_found": not entries})

    # ========================================================== booking
    def _task(self, state: DialogueState, parse: ParseResult, correction: bool) -> Decision:
        notes: list[str] = []
        delta = parse.slots.model_copy()

        # A correction after a confirmed booking = reschedule that booking.
        if state.phase == Phase.BOOKED:
            booked = state.active_booking()
            if correction and booked:
                state.slots = BookingSlots(doctor=booked.doctor, specialty=booked.specialty,
                                           service=booked.service, date=booked.date,
                                           time=booked.time)
                state.reschedule_of = booked.booking_id
                state.auto_doctor = False
                notes.append(f"reschedule:{booked.booking_id}")
            else:
                state.reset_flow()
                notes.append("new_booking")
        # "Actually Friday" with nothing in progress is simply a booking request.
        if correction and state.slots.is_empty():
            correction = False

        # Guardrails: never merge a value the NLU flagged as unusable.
        problem = _blocking_problem(parse.warnings)
        if problem and problem[0] in ("date_in_past", "date_too_far"):
            delta.date = None
        if any(w.startswith("doctor_specialty_mismatch") for w in parse.warnings):
            delta.specialty = None          # the named doctor wins; read-back shows theirs
            notes.append("doctor_specialty_mismatch:doctor_kept")

        changed = self._merge(state, delta)

        if problem:
            kind, detail = problem
            state.pending_slot = BLOCKING_WARNINGS[kind]
            if state.phase in (Phase.IDLE, Phase.AWAITING_CONFIRMATION, Phase.CHOOSING_ALTERNATIVE):
                state.phase = Phase.COLLECTING
            state.alternatives = []
            notes.append(f"rejected:{kind}")
            return Decision(Action.INVALID_INPUT, {"problem": kind, "detail": detail}, notes)

        if correction and not changed:
            if not delta.filled():          # "change it" - change what?
                return Decision(Action.ASK_WHAT_TO_CHANGE, self._change_facts(state), notes)
            correction = False              # restated the same value: just continue

        d = self._advance(state, changed if correction else None)
        d.notes[:0] = notes + ([f"changed:{','.join(changed)}"] if changed else [])
        return d

    def _merge(self, state: DialogueState, delta: Slots) -> dict[str, Any]:
        """Overlay this turn's values on the booking in progress. Returns what changed."""
        s = state.slots
        changed: dict[str, Any] = {}
        for f in BOOKING_FIELDS:
            v = getattr(delta, f)
            if v is not None and v != getattr(s, f):
                setattr(s, f, v)
                changed[f] = v
        if delta.doctor:
            state.auto_doctor = False
            spec = self.backend.specialty_of(delta.doctor)
            if spec:
                s.specialty = spec          # keep doctor and specialty consistent
        elif delta.specialty and s.doctor and self.backend.specialty_of(s.doctor) != delta.specialty:
            s.doctor = None                 # new specialty: the old doctor no longer fits
            state.auto_doctor = False
            changed["doctor"] = None
        return changed

    def _advance(self, state: DialogueState, changed: Optional[dict] = None) -> Decision:
        """Move the booking forward as far as the current slots allow."""
        s = state.slots
        missing = s.missing()
        if missing:
            state.phase = Phase.COLLECTING
            state.pending_slot = missing[0]
            state.alternatives = []
            have = {k: v for k, v in s.public().items() if v}
            return Decision(Action.ASK_MISSING_SLOT, {"missing": missing, "have": have},
                            [f"missing:{','.join(missing)}"])

        state.pending_slot = None
        # A doctor we picked for a specialty request is not a user constraint.
        doctor = None if state.auto_doctor else s.doctor
        avail = self.backend.check(doctor, s.specialty, s.date, s.time)
        if avail.available:
            if s.doctor != avail.doctor:
                s.doctor = avail.doctor
                state.auto_doctor = True
            s.specialty = avail.specialty or s.specialty
            state.phase = Phase.AWAITING_CONFIRMATION
            state.alternatives = []
            if changed:
                return Decision(Action.CORRECTION_APPLIED,
                                {"changed": changed, "current": s.public()}, ["available"])
            return Decision(Action.CONFIRM_BOOKING, s.public(), ["available"])

        requested = s.public()
        if avail.alternatives:
            state.phase = Phase.CHOOSING_ALTERNATIVE
            state.alternatives = avail.alternatives
            return Decision(Action.OFFER_ALTERNATIVES,
                            {"requested": requested, "alternatives": avail.alternatives,
                             "reason": avail.reason}, [f"unavailable:{avail.reason}"])
        state.phase = Phase.COLLECTING
        state.pending_slot = "date"
        state.alternatives = []
        return Decision(Action.SLOT_UNAVAILABLE,
                        {"requested": requested, "alternatives": [], "reason": avail.reason},
                        [f"unavailable:{avail.reason}", "no_alternatives"])

    def _choose(self, state: DialogueState, idx: int) -> Decision:
        alt = state.alternatives[idx]
        s = state.slots
        s.doctor, s.date, s.time = alt["doctor"], alt["date"], alt["time"]
        s.specialty = self.backend.specialty_of(alt["doctor"]) or s.specialty
        state.auto_doctor = False
        d = self._advance(state)
        d.notes.insert(0, f"chose_alternative:{idx + 1}")
        return d

    def _confirm(self, state: DialogueState) -> Decision:
        if state.phase == Phase.AWAITING_CONFIRMATION:
            s = state.slots
            try:
                booking_id = self.backend.book(s.doctor, s.date, s.time, state.session_id,
                                               service=s.service)
            except SlotTaken:
                d = self._advance(state)        # re-check: offers alternatives
                d.notes.insert(0, "slot_taken_at_booking")
                return d
            facts = {"doctor": s.doctor, "specialty": s.specialty, "date": s.date,
                     "time": s.time, "booking_id": booking_id}
            notes = [f"booked:{booking_id}"]
            if state.reschedule_of:
                self.backend.cancel(state.reschedule_of)
                for b in state.bookings:
                    if b.booking_id == state.reschedule_of:
                        b.status = "cancelled"
                facts["rescheduled_from"] = state.reschedule_of
                notes.append(f"cancelled:{state.reschedule_of}")
            state.bookings.append(Booking(booking_id=booking_id, doctor=s.doctor,
                                          specialty=s.specialty, service=s.service,
                                          date=s.date, time=s.time))
            state.reset_flow()
            state.phase = Phase.BOOKED
            return Decision(Action.BOOKING_CONFIRMED, facts, notes)

        if state.phase == Phase.CHOOSING_ALTERNATIVE:   # "yes" to "which one?" - ask again
            return Decision(Action.OFFER_ALTERNATIVES,
                            {"requested": state.slots.public(),
                             "alternatives": state.alternatives}, ["yes_without_choice"])
        if state.phase == Phase.COLLECTING:             # "ok" while we wait for a slot
            return self._advance(state)
        return Decision(Action.CLARIFY, {}, ["confirm_with_nothing_pending"])

    def _deny(self, state: DialogueState) -> Decision:
        if state.phase in (Phase.AWAITING_CONFIRMATION, Phase.CHOOSING_ALTERNATIVE,
                           Phase.COLLECTING):
            state.phase = Phase.COLLECTING
            state.alternatives = []
            state.pending_slot = None
            return Decision(Action.ASK_WHAT_TO_CHANGE, self._change_facts(state), ["declined"])
        return Decision(Action.CLARIFY, {}, ["deny_with_nothing_pending"])

    @staticmethod
    def _change_facts(state: DialogueState) -> dict[str, Any]:
        cur = {k: v for k, v in state.slots.public().items() if v}
        return {"current": cur, "rescheduling": bool(state.reschedule_of)}

    # ============================================================ helpers
    @staticmethod
    def _recover_slot_answer(state: DialogueState, text: str,
                             today: date) -> Optional[tuple[Slots, list[str]]]:
        """Expected-slot biasing. While a booking is in progress, a message the NLU
        could not classify (e.g. a bare '10:30' or '2026-12-01') is read as the
        date/time we are waiting for, if it is one. Returns (slots, warnings)."""
        if state.phase not in (Phase.COLLECTING, Phase.CHOOSING_ALTERNATIVE,
                               Phase.AWAITING_CONFIRMATION):
            return None
        t = text.lower()
        time = dates.resolve_time(t)
        d = dates.resolve_date(t, today)
        if time is None and d is None:
            return None
        warnings = []
        if d is not None and d < today:
            warnings.append(f"date_in_past:{d.isoformat()}")
        return Slots(time=time, date=d.isoformat() if d else None), warnings
