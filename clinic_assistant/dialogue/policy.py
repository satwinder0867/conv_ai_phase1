"""Dialogue policy: merges each turn into the booking state and decides the next action.

Deterministic by design (no model calls), so every decision is unit-testable. The policy
returns an `Action` plus `facts`; wording is left to the renderer.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Optional

from clinic_assistant.dialogue.backend import ClinicBackend, SlotTaken
from clinic_assistant.dialogue.state import (
    BOOKING_FIELDS, PATIENT_FIELDS, Booking, BookingSlots, DialogueState, Phase, mask_phone,
)
from clinic_assistant.nlu import dates
from clinic_assistant.schemas import Action, Intent, ParseResult, Slots

log = logging.getLogger(__name__)

# NLU warnings that make a value unusable, mapped to the slot to ask for again.
BLOCKING_WARNINGS = {
    "unknown_doctor": "doctor",
    "unknown_specialty": "doctor",
    "unknown_service": "doctor",
    "date_in_past": "date",
    "date_too_far": "date",
    "invalid_date": "date",
    "invalid_time": "time",
}
# Picking an offered option by position: "the second one", "option 2", "2".
_ORDINALS = [
    (re.compile(r"\b(first|1st|option 1|earliest)\b|^\s*1\s*$", re.I), 0),
    (re.compile(r"\b(second|2nd|option 2)\b|^\s*2\s*$", re.I), 1),
    (re.compile(r"\b(third|3rd|option 3)\b|^\s*3\s*$", re.I), 2),
    (re.compile(r"\b(last|final|latest)\b", re.I), -1),
]

# Time-of-day answers as (start, end) minutes; clipped to clinic hours when used.
PERIODS = {
    "morning": (0, 12 * 60),
    "afternoon": (12 * 60, 17 * 60),
    "evening": (15 * 60, 24 * 60),
    "anytime": (0, 24 * 60),
}
_PERIOD_RE = re.compile(r"\b(morning|forenoon|afternoon|evening|any ?time|whenever)\b", re.I)
_BARE_HOUR = re.compile(r"(?<![\d:])\b(\d{1,2})\b(?![:\d])")
SLOT_STEP = 30
MAX_SUGGESTIONS = 3
DAY_SEARCH = 21


def _period(text: str) -> Optional[str]:
    """Normalised time-of-day word in the text, if any."""
    m = _PERIOD_RE.search(text)
    if not m:
        return None
    word = m.group(1).lower().replace(" ", "")
    return {"forenoon": "morning", "whenever": "anytime"}.get(word, word)


def _bare_hour(text: str) -> Optional[str]:
    """Read a bare hour as 'HH:00' ("morning 10" -> 10:00, "4" -> 16:00)."""
    m = _BARE_HOUR.search(text)
    if not m:
        return None
    h = int(m.group(1))
    period = _period(text)
    if h > 23 or h == 0:
        return None
    if h > 12:
        pass
    elif period == "morning":
        h = h % 12
    elif period in ("afternoon", "evening"):
        h = h if h == 12 else h + 12
    elif 1 <= h <= 7:
        h += 12
    return f"{h:02d}:00"


_PHONE_RE = re.compile(r"(?:\+?91[\s-]?|0)?([6-9](?:[\s-]?\d){9})(?!\d)")
_DIGIT_RUN = re.compile(r"\d[\d\s-]{6,}\d")
_NAME_PREFIX = re.compile(
    r"^\s*(?:(?:my|the|patient'?s?)\s+)?(?:full\s+)?name\s+is\s+|^\s*(?:i\s+am|i'?m|this\s+is|it'?s)\s+",
    re.I)
_NAME_CUE = re.compile(r"\b(?:my|patient'?s?)\s+(?:full\s+)?name\s+is\s+(.+)", re.I)
_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z .'-]{1,49}$")
_CANCEL_RE = re.compile(r"\b(cancel|call off)\b", re.I)
_ABANDON_RE = re.compile(r"^\s*(cancel|stop|never ?mind|forget (it|about it)|leave it|quit)\b", re.I)
_REF_RE = re.compile(r"\bcc-?(\d{3,})\b", re.I)
_NOT_A_NAME = re.compile(r"^(dr\.?|doctor)\b|\b(book|appointment|tomorrow|today|yes|no)\b", re.I)


def _phone(text: str) -> Optional[str]:
    """Indian mobile number in the text as 10 digits (accepts +91/0 and spaces), or None."""
    m = _PHONE_RE.search(text)
    return re.sub(r"\D", "", m.group(1)) if m else None


def _name(text: str) -> Optional[str]:
    """Patient name from a reply such as 'my name is ravi kumar', title-cased, or None."""
    t = _PHONE_RE.sub(" ", text)
    t = _NAME_PREFIX.sub("", t).strip(" ,.;:!")
    t = re.sub(r"\s+", " ", t)
    if not _NAME_RE.match(t) or _NOT_A_NAME.search(t) or sum(c.isalpha() for c in t) < 2:
        return None
    return " ".join(w[:1].upper() + w[1:] for w in t.split(" "))


def _stray_doctor(parse: ParseResult, text: str) -> bool:
    """True when the only thing the NLU found is a doctor matched by part of what is really
    a person's full name: 'Priya Sharma' is not Dr. Priya Nair, 'Rahul Verma' is not
    Dr. Rohan Verma. A name made only of the doctor's own names still picks the doctor."""
    s = parse.slots
    if not s.doctor or s.specialty or s.service or s.date or s.time:
        return False
    if re.search(r"\b(dr\.?|doctor)\b", text, re.I):
        return False
    name = _name(text)
    if not name or len(name.split()) < 2:
        return False
    words = set(name.lower().split())
    parts = re.sub(r"^dr\.?\s+", "", s.doctor, flags=re.I).lower().split()
    return not words <= set(parts)


def _mins(hhmm: str) -> int:
    """'HH:MM' -> minutes since midnight."""
    return int(hhmm[:2]) * 60 + int(hhmm[3:])


@dataclass
class Decision:
    """The policy's output: what to do, the facts the reply may state, and a trace of why."""

    action: Action
    facts: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def _blocking_problem(warnings: list[str]) -> Optional[tuple[str, str]]:
    """First blocking NLU warning as (kind, detail), or None."""
    for w in warnings:
        kind, _, detail = w.partition(":")
        if kind in BLOCKING_WARNINGS:
            return kind, detail
    return None


def _ordinal(text: str, n: int) -> Optional[int]:
    """Index of the option picked by position among `n` offered, or None."""
    if n == 0:
        return None
    for pattern, idx in _ORDINALS:
        if pattern.search(text):
            idx = idx if idx >= 0 else n - 1
            return idx if idx < n else None
    return None


class DialoguePolicy:
    """Decides the next action from the dialogue state and the NLU parse."""

    def __init__(self, backend: ClinicBackend):
        self.backend = backend

    def decide(self, state: DialogueState, parse: ParseResult, today: date,
               text: str = "") -> Decision:
        """Choose the next action for this turn. Mutates `state`."""
        text = text or parse.raw_text
        intent = parse.intent

        # Safety first: an emergency ends any flow in progress.
        if intent == Intent.EMERGENCY:
            state.reset_flow()
            state.settle()
            return Decision(Action.EMERGENCY_REDIRECT, {}, ["emergency"])

        cancel = self._cancellation(state, parse, text, today)
        if cancel is not None:
            state.clarify_streak = 0
            return cancel

        patient = self._patient_details(state, parse, text)
        if patient is not None:
            state.clarify_streak = 0
            return patient

        # "the second one" picks an offered alternative, however the NLU labelled it.
        if state.phase == Phase.CHOOSING_ALTERNATIVE and (
                intent in (Intent.UNKNOWN, Intent.CONFIRM)
                or intent in (Intent.BOOK_APPOINTMENT, Intent.MODIFY_BOOKING)
                and not parse.slots.date and not parse.slots.time):
            idx = _ordinal(text, len(state.alternatives))
            if idx is None and intent == Intent.CONFIRM and len(state.alternatives) == 1:
                idx = 0
            if idx is not None:
                return self._choose(state, idx)

        # The NLU could not classify the message; it may still be the slot we asked for.
        if parse.needs_clarification or intent == Intent.UNKNOWN:
            recovered = self._recover_slot_answer(state, text, today)
            if recovered is None and _period(text) and self._wants_time(state):
                state.clarify_streak = 0
                return self._period_answer(state, _period(text))
            if recovered is None:
                state.clarify_streak += 1
                return Decision(Action.CLARIFY, {},
                                [f"clarify:{parse.clarification_reason or 'unknown_intent'}"])
            slots, warnings = recovered
            # A bare value during a read-back changes the booking rather than filling a gap.
            correction = state.phase in (Phase.AWAITING_CONFIRMATION, Phase.BOOKED)
            parse = parse.model_copy(update={
                "intent": Intent.MODIFY_BOOKING if correction else Intent.BOOK_APPOINTMENT,
                "slots": slots, "warnings": warnings, "needs_clarification": False})
            state.clarify_streak = 0
            d = self._task(state, parse, correction=correction)
            d.notes.insert(0, "recovered_slot_answer")
            return d
        state.clarify_streak = 0

        if intent == Intent.GREETING:
            return Decision(Action.GREET, {"clinic_name": self.backend.clinic_name()})
        if intent == Intent.OUT_OF_SCOPE:
            return Decision(Action.OUT_OF_SCOPE, {})
        if intent == Intent.ASK_HOURS:
            return self._hours(parse, today)
        if intent == Intent.ASK_DIRECTORY:
            return self._directory(state, parse)
        if intent == Intent.CONFIRM:
            return self._confirm(state)
        if intent == Intent.DENY:
            return self._deny(state)
        if intent in (Intent.BOOK_APPOINTMENT, Intent.MODIFY_BOOKING):
            parse = self._from_directory_answer(state, parse)
            if not parse.slots.time and not parse.slots.date and _period(text) \
                    and self._wants_time(state):
                return self._period_answer(state, _period(text))
            return self._task(state, parse, correction=intent == Intent.MODIFY_BOOKING)
        return Decision(Action.CLARIFY, {}, [f"unhandled_intent:{intent.value}"])

    def _hours(self, parse: ParseResult, today: date) -> Decision:
        """Opening hours for the asked weekday or date, defaulting to today."""
        s = parse.slots
        if s.weekday:
            wd = s.weekday
        elif s.date:
            wd = dates.WEEKDAYS[date.fromisoformat(s.date).weekday()]
        else:
            wd = dates.WEEKDAYS[today.weekday()]
        hours = self.backend.hours(wd)
        return Decision(Action.ANSWER_HOURS, {"weekday": wd, "hours": hours, "closed": hours is None})

    @staticmethod
    def _from_directory_answer(state: DialogueState, parse: ParseResult) -> ParseResult:
        """'Book on Wednesday at 3pm' right after a directory answer that named exactly one
        doctor means that doctor; the user should not have to repeat the name."""
        doctor = state.directory_doctor
        state.directory_doctor = None
        s = parse.slots
        if (not doctor or state.last_action != Action.ANSWER_DIRECTORY
                or state.phase not in (Phase.IDLE, Phase.BOOKED)
                or s.doctor or s.specialty or s.service):
            return parse
        return parse.model_copy(update={"slots": s.model_copy(update={"doctor": doctor})})

    def _directory(self, state: DialogueState, parse: ParseResult) -> Decision:
        """Answer a directory question, rejecting names the NLU could not resolve. Remembers
        the doctor when exactly one was named, so a booking that follows can use it."""
        problem = _blocking_problem(parse.warnings)
        if problem and problem[0].startswith("unknown_"):
            return Decision(Action.INVALID_INPUT, {"problem": problem[0], "detail": problem[1]})
        s = parse.slots
        entries = self.backend.directory(doctor=s.doctor, specialty=s.specialty, service=s.service)
        doctors = [e["name"] for e in entries if "name" in e]
        state.directory_doctor = doctors[0] if len(doctors) == 1 else None
        return Decision(Action.ANSWER_DIRECTORY, {"entries": entries, "not_found": not entries})

    def _task(self, state: DialogueState, parse: ParseResult, correction: bool) -> Decision:
        """Apply a booking request or correction to the state and move the booking forward."""
        notes: list[str] = []
        delta = parse.slots.model_copy()

        # After a booking, a correction reschedules it; anything else starts a new booking.
        if state.phase == Phase.BOOKED:
            booked = state.active_booking()
            if correction and booked:
                state.slots = BookingSlots(doctor=booked.doctor, specialty=booked.specialty,
                                           service=booked.service, date=booked.date,
                                           time=booked.time, patient_name=booked.patient_name,
                                           phone=booked.phone)
                state.reschedule_of = booked.booking_id
                state.auto_doctor = False
                notes.append(f"reschedule:{booked.booking_id}")
            else:
                state.reset_flow()
                notes.append("new_booking")
        if correction and state.slots.is_empty():
            correction = False

        # Never merge values the NLU flagged as unusable.
        problem = _blocking_problem(parse.warnings)
        if problem and problem[0] in ("date_in_past", "date_too_far"):
            delta.date = None
        if any(w.startswith("doctor_specialty_mismatch") for w in parse.warnings):
            delta.specialty = None  # the named doctor wins; the read-back shows their specialty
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
            if not delta.filled():
                return Decision(Action.ASK_WHAT_TO_CHANGE, self._change_facts(state), notes)
            correction = False

        d = self._advance(state, changed if correction else None)
        d.notes[:0] = notes + ([f"changed:{','.join(changed)}"] if changed else [])
        return d

    def _merge(self, state: DialogueState, delta: Slots) -> dict[str, Any]:
        """Overlay this turn's slot values on the booking. Returns the fields that changed."""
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
                s.specialty = spec
        elif delta.specialty and s.doctor and self.backend.specialty_of(s.doctor) != delta.specialty:
            s.doctor = None
            state.auto_doctor = False
            changed["doctor"] = None
        return changed

    def _advance(self, state: DialogueState, changed: Optional[dict] = None) -> Decision:
        """Progress the booking as far as current slots allow: ask, check, confirm or offer options."""
        s = state.slots
        missing = s.missing()
        # Validate the day before asking for a time on it.
        if s.date and (s.doctor or s.specialty):
            day = self._day_unavailable(state)
            if day is not None:
                return day
        if missing:
            state.phase = Phase.COLLECTING
            state.pending_slot = missing[0]
            state.alternatives = []
            have = {k: v for k, v in s.public().items() if v}
            return Decision(Action.ASK_MISSING_SLOT, {"missing": missing, "have": have},
                            [f"missing:{','.join(missing)}"])

        state.pending_slot = None
        # A backend-chosen doctor is not a user constraint: let any doctor of the specialty match.
        doctor = None if state.auto_doctor else s.doctor
        avail = self.backend.check(doctor, s.specialty, s.date, s.time)
        if avail.available:
            if s.doctor != avail.doctor:
                s.doctor = avail.doctor
                state.auto_doctor = True
            s.specialty = avail.specialty or s.specialty
            state.alternatives = []
            # Personal details are requested only once the slot is known to be free.
            patient_missing = s.missing_patient()
            if patient_missing:
                state.phase = Phase.COLLECTING
                state.pending_slot = patient_missing[0]
                have = {k: v for k, v in s.public().items() if v}
                return Decision(Action.ASK_MISSING_SLOT, {"missing": patient_missing, "have": have},
                                ["available", f"missing:{','.join(patient_missing)}"])
            state.phase = Phase.AWAITING_CONFIRMATION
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
        """Apply the option at `idx` from the offered alternatives."""
        alt = state.alternatives[idx]
        s = state.slots
        s.date = alt["date"]
        if alt.get("time"):
            s.time = alt["time"]
        if alt.get("doctor"):
            s.doctor = alt["doctor"]
            s.specialty = self.backend.specialty_of(alt["doctor"]) or s.specialty
            state.auto_doctor = False
        d = self._advance(state)
        d.notes.insert(0, f"chose_alternative:{idx + 1}")
        return d

    def _confirm(self, state: DialogueState) -> Decision:
        """Handle "yes": book if awaiting confirmation, otherwise re-prompt for what is pending."""
        if state.phase == Phase.AWAITING_CONFIRMATION:
            s = state.slots
            try:
                booking_id = self.backend.book(s.doctor, s.date, s.time, state.session_id,
                                               service=s.service, patient_name=s.patient_name,
                                               phone=s.phone)
            except SlotTaken:  # taken between check and book: re-check and offer options
                d = self._advance(state)
                d.notes.insert(0, "slot_taken_at_booking")
                return d
            facts = {"doctor": s.doctor, "specialty": s.specialty, "date": s.date,
                     "time": s.time, "patient_name": s.patient_name,
                     "phone": mask_phone(s.phone), "booking_id": booking_id}
            notes = [f"booked:{booking_id}"]
            if state.reschedule_of:
                self.backend.cancel(state.reschedule_of)
                old = state.find_booking(state.reschedule_of)
                if old:
                    old.status = "rescheduled"
                facts["rescheduled_from"] = state.reschedule_of
                notes.append(f"cancelled:{state.reschedule_of}")
            state.bookings.append(Booking(booking_id=booking_id, doctor=s.doctor,
                                          specialty=s.specialty, service=s.service,
                                          date=s.date, time=s.time,
                                          patient_name=s.patient_name, phone=s.phone))
            state.reset_flow()
            state.phase = Phase.BOOKED
            return Decision(Action.BOOKING_CONFIRMED, facts, notes)

        if state.phase == Phase.CHOOSING_ALTERNATIVE:
            return Decision(Action.OFFER_ALTERNATIVES,
                            {"requested": state.slots.public(),
                             "alternatives": state.alternatives}, ["yes_without_choice"])
        if state.phase == Phase.COLLECTING:
            return self._advance(state)
        return Decision(Action.CLARIFY, {}, ["confirm_with_nothing_pending"])

    def _deny(self, state: DialogueState) -> Decision:
        """Handle "no": keep the details and ask what to change."""
        if state.phase in (Phase.AWAITING_CONFIRMATION, Phase.CHOOSING_ALTERNATIVE,
                           Phase.COLLECTING):
            state.phase = Phase.COLLECTING
            state.alternatives = []
            state.pending_slot = None
            return Decision(Action.ASK_WHAT_TO_CHANGE, self._change_facts(state), ["declined"])
        return Decision(Action.CLARIFY, {}, ["deny_with_nothing_pending"])

    def _cancellation(self, state: DialogueState, parse: ParseResult, text: str,
                      today: date) -> Optional[Decision]:
        """Handle cancelling a confirmed booking or abandoning one in progress.
        None when the message is not about cancelling."""
        if state.phase == Phase.AWAITING_CANCEL_CONFIRMATION:
            target = state.find_booking(state.cancel_target or "")
            if target and parse.intent == Intent.CONFIRM:
                return self._cancel_booking(state, target)
            if target and parse.intent == Intent.DENY:
                state.cancel_target = None
                state.settle()
                return Decision(Action.CANCEL_ABORTED, {"booking": target.summary()},
                                ["cancel_aborted"])
            state.cancel_target = None          # moved on to something else
            state.settle()

        if state.phase == Phase.CHOOSING_BOOKING:
            options = [b for b in (state.find_booking(i) for i in state.cancel_options)
                       if b and b.status == "confirmed"]
            idx = _ordinal(text, len(options))
            picked = [options[idx]] if idx is not None else \
                self._match_bookings(options, parse, text, today)
            if len(picked) == 1:
                return self._ask_cancel_confirmation(state, picked[0])
            if parse.intent == Intent.DENY:
                state.cancel_options = []
                state.settle()
                return Decision(Action.CANCEL_ABORTED, {"booking": None}, ["cancel_aborted"])
            state.cancel_options = []
            state.settle()

        if not (_CANCEL_RE.search(text) or _ABANDON_RE.search(text)):
            return None
        # During a booking, "cancel" / "never mind" stops that booking, unless a reference
        # to an existing booking is given.
        in_progress = state.phase in (Phase.COLLECTING, Phase.AWAITING_CONFIRMATION,
                                      Phase.CHOOSING_ALTERNATIVE)
        if in_progress and not _REF_RE.search(text):
            rescheduling = bool(state.reschedule_of)
            state.reset_flow()
            state.settle()
            return Decision(Action.FLOW_ABANDONED, {"rescheduling": rescheduling},
                            ["flow_abandoned"])
        if not _CANCEL_RE.search(text):
            return None
        return self._cancel_request(state, parse, text, today)

    def _cancel_request(self, state: DialogueState, parse: ParseResult, text: str,
                        today: date) -> Decision:
        """Find which confirmed booking the user wants to cancel, then confirm or ask which."""
        active = state.active_bookings()
        ref = _REF_RE.search(text)
        if ref:
            booking = state.find_booking(f"CC-{ref.group(1)}")
            candidates = [booking] if booking and booking.status == "confirmed" else []
        else:
            candidates = self._match_bookings(active, parse, text, today)
        if not candidates:
            return Decision(Action.NO_BOOKING, {}, ["no_matching_booking"])
        if len(candidates) == 1:
            return self._ask_cancel_confirmation(state, candidates[0])
        state.phase = Phase.CHOOSING_BOOKING
        state.cancel_options = [b.booking_id for b in candidates]
        return Decision(Action.CHOOSE_BOOKING,
                        {"bookings": [b.summary() for b in candidates]},
                        [f"choose_booking:{len(candidates)}"])

    @staticmethod
    def _match_bookings(bookings: list[Booking], parse: ParseResult, text: str,
                        today: date) -> list[Booking]:
        """Narrow bookings by any date, doctor or specialty in the message; all if none given."""
        s = parse.slots
        day = s.date
        if not day:
            found = dates.resolve_date(text.lower(), today)
            day = found.isoformat() if found else None
        out = bookings
        if day:
            out = [b for b in out if b.date == day]
        if s.doctor:
            out = [b for b in out if b.doctor == s.doctor]
        elif s.specialty:
            out = [b for b in out if b.specialty == s.specialty]
        return out

    @staticmethod
    def _ask_cancel_confirmation(state: DialogueState, booking: Booking) -> Decision:
        """Cancelling is irreversible, so read the booking back and wait for a yes."""
        state.phase = Phase.AWAITING_CANCEL_CONFIRMATION
        state.cancel_target = booking.booking_id
        state.cancel_options = []
        return Decision(Action.CONFIRM_CANCEL, {"booking": booking.summary()},
                        [f"confirm_cancel:{booking.booking_id}"])

    def _cancel_booking(self, state: DialogueState, booking: Booking) -> Decision:
        """Release the slot in the backend and mark the booking cancelled."""
        state.cancel_target = None
        if not self.backend.cancel(booking.booking_id):
            state.settle()
            return Decision(Action.NO_BOOKING, {}, [f"cancel_failed:{booking.booking_id}"])
        booking.status = "cancelled"
        state.settle()
        return Decision(Action.BOOKING_CANCELLED, {"booking": booking.summary()},
                        [f"cancelled:{booking.booking_id}"])

    def _patient_details(self, state: DialogueState, parse: ParseResult,
                         text: str) -> Optional[Decision]:
        """Take the patient's name/phone from the message when it is being asked for or is
        stated explicitly during a booking. None when the message is about something else."""
        if parse.intent in (Intent.EMERGENCY, Intent.OUT_OF_SCOPE, Intent.DENY, Intent.CONFIRM):
            return None
        in_flow = state.phase in (Phase.COLLECTING, Phase.AWAITING_CONFIRMATION,
                                  Phase.CHOOSING_ALTERNATIVE)
        if not in_flow:
            return None
        asking = state.pending_slot if state.pending_slot in PATIENT_FIELDS else None
        # Messages carrying appointment details are handled by the normal booking path.
        if parse.slots.date or parse.slots.time:
            return None

        s = state.slots
        changed: dict[str, Any] = {}
        phone = _phone(text)
        if phone:
            if phone != s.phone:
                changed["phone"] = mask_phone(phone)
            s.phone = phone
        name_text = _NAME_CUE.search(text)
        stray = _stray_doctor(parse, text)
        if asking == "patient_name" or name_text or stray:
            name = _name(name_text.group(1) if name_text else text)
            if name:
                if name != s.patient_name:
                    changed["patient_name"] = name
                s.patient_name = name
            elif asking == "patient_name" and not phone:
                if parse.slots.filled():
                    return None            # e.g. "Dr Mehta": a booking change, not a name
                return Decision(Action.INVALID_INPUT, {"problem": "invalid_name", "detail": ""},
                                ["rejected:invalid_name"])
        if asking == "phone" and not phone:
            if _DIGIT_RUN.search(text) or not parse.slots.filled():
                return Decision(Action.INVALID_INPUT, {"problem": "invalid_phone", "detail": ""},
                                ["rejected:invalid_phone"])
            return None
        if not changed and not (phone or name_text or stray):
            return None

        notes = [f"captured:{','.join(changed) or 'unchanged'}"]
        if stray:
            notes.append(f"ignored_doctor:{parse.slots.doctor}")
        correction = state.phase == Phase.AWAITING_CONFIRMATION and bool(changed)
        d = self._advance(state, changed if correction else None)
        d.notes[:0] = notes
        return d

    def _working_days(self, state: DialogueState) -> set[str]:
        """Weekdays the chosen doctor (or any doctor of the specialty) works."""
        s = state.slots
        if s.doctor and not state.auto_doctor:
            entries = self.backend.directory(doctor=s.doctor)
        else:
            entries = self.backend.directory(specialty=s.specialty)
        days = {d for e in entries for d in e.get("days", [])}
        return days or set(dates.WEEKDAYS)  # unknown: leave it to check()

    def _day_unavailable(self, state: DialogueState) -> Optional[Decision]:
        """None if the chosen date works, else a decision offering the next working days."""
        s = state.slots
        day = date.fromisoformat(s.date)
        days = self._working_days(state)
        if self.backend.hours(dates.WEEKDAYS[day.weekday()]) and \
                dates.WEEKDAYS[day.weekday()] in days:
            return None
        reason = "clinic_closed" if not self.backend.hours(dates.WEEKDAYS[day.weekday()]) \
            else "doctor_not_working"
        doctor = None if state.auto_doctor else s.doctor
        alts: list[dict[str, Any]] = []
        for i in range(1, DAY_SEARCH + 1):
            d = day + timedelta(days=i)
            wd = dates.WEEKDAYS[d.weekday()]
            if self.backend.hours(wd) and wd in days:
                alt = {"doctor": doctor, "specialty": s.specialty, "date": d.isoformat()}
                if s.time:
                    alt["time"] = s.time
                alts.append(alt)
                if len(alts) >= MAX_SUGGESTIONS:
                    break
        requested = {k: v for k, v in s.public().items() if v}
        state.pending_slot = None
        if not alts:
            state.phase = Phase.COLLECTING
            state.pending_slot = "date"
            return Decision(Action.SLOT_UNAVAILABLE,
                            {"requested": requested, "alternatives": [], "reason": reason},
                            [f"day_unavailable:{reason}"])
        state.phase = Phase.CHOOSING_ALTERNATIVE
        state.alternatives = alts
        return Decision(Action.OFFER_ALTERNATIVES,
                        {"requested": requested, "alternatives": alts, "reason": reason},
                        [f"day_unavailable:{reason}"])

    @staticmethod
    def _wants_time(state: DialogueState) -> bool:
        """True if a time was asked for, or date-only options are on offer."""
        if state.pending_slot == "time":
            return True
        return state.phase == Phase.CHOOSING_ALTERNATIVE and bool(state.alternatives) \
            and not any(a.get("time") for a in state.alternatives)

    def _period_answer(self, state: DialogueState, period: str) -> Decision:
        """Handle "morning"/"afternoon"/"anytime"; uses the first offered day if days were on offer."""
        notes = ["period_answer"]
        if state.phase == Phase.CHOOSING_ALTERNATIVE and state.alternatives:
            alt = state.alternatives[0]
            state.slots.date = alt["date"]
            if alt.get("doctor"):
                state.slots.doctor = alt["doctor"]
            notes.append("took_first_offered_day")
        d = self._suggest_times(state, period)
        d.notes[:0] = notes
        return d

    def _suggest_times(self, state: DialogueState, period: str) -> Decision:
        """Offer up to MAX_SUGGESTIONS free slots within `period` on the chosen date."""
        s = state.slots
        if not (s.date and (s.doctor or s.specialty)):
            return self._advance(state)
        hours = self.backend.hours(dates.WEEKDAYS[date.fromisoformat(s.date).weekday()])
        if not hours:
            return self._advance(state)
        open_, close = (_mins(x) for x in hours.split("-"))
        lo, hi = PERIODS[period]
        start, end = max(open_, lo), min(close, hi)
        doctor = None if state.auto_doctor else s.doctor
        options: list[dict[str, Any]] = []
        t = start + (-start) % SLOT_STEP  # round up to the slot grid
        while t + SLOT_STEP <= end and len(options) < MAX_SUGGESTIONS:
            hhmm = f"{t // 60:02d}:{t % 60:02d}"
            a = self.backend.check(doctor, s.specialty, s.date, hhmm)
            if a.available:
                options.append({"doctor": a.doctor, "date": s.date, "time": hhmm})
            t += SLOT_STEP
        have = {k: v for k, v in s.public().items() if v}
        if not options:
            state.phase = Phase.COLLECTING
            state.pending_slot = "time"
            return Decision(Action.SLOT_UNAVAILABLE,
                            {"requested": have, "alternatives": [],
                             "reason": f"no_free_{period}_slots"}, [f"no_free_{period}_slots"])
        state.phase = Phase.CHOOSING_ALTERNATIVE
        state.pending_slot = None
        state.alternatives = options
        return Decision(Action.SUGGEST_TIMES,
                        {"period": period, "have": have, "options": options},
                        [f"suggested:{len(options)}"])

    @staticmethod
    def _change_facts(state: DialogueState) -> dict[str, Any]:
        """Facts for ASK_WHAT_TO_CHANGE."""
        cur = {k: v for k, v in state.slots.public().items() if v}
        return {"current": cur, "rescheduling": bool(state.reschedule_of)}

    @staticmethod
    def _recover_slot_answer(state: DialogueState, text: str,
                             today: date) -> Optional[tuple[Slots, list[str]]]:
        """Read an unparsed message as the date/time being waited for. Returns (slots, warnings) or None."""
        if state.phase not in (Phase.COLLECTING, Phase.CHOOSING_ALTERNATIVE,
                               Phase.AWAITING_CONFIRMATION):
            return None
        t = text.lower()
        time = dates.resolve_time(t)
        d = dates.resolve_date(t, today)
        if time is None and d is None and (state.pending_slot == "time"
                                           or state.phase == Phase.AWAITING_CONFIRMATION):
            time = _bare_hour(t)
        if time is None and d is None:
            return None
        warnings = []
        if d is not None and d < today:
            warnings.append(f"date_in_past:{d.isoformat()}")
        return Slots(time=time, date=d.isoformat() if d else None), warnings
