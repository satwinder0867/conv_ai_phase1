"""Rule-based NLU: the fast, free, deterministic half of the hybrid.

It does two jobs:
  1. answer on its own when the utterance is clear (high confidence), and
  2. decide WHEN IT SHOULD NOT answer - `escalate=True` hands the turn to the LLM.

Knowing when you don't know is the important part; see `RuleOutcome.reasons`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from clinic_assistant.nlu import dates
from clinic_assistant.nlu.entities import Gazetteer
from clinic_assistant.nlu.preprocess import Preprocessed
from clinic_assistant.schemas import ConversationContext, Intent, ParseResult, Slots

# --------------------------------------------------------------------------
# Intent patterns. Strength = how sure we are when the pattern fires.
# --------------------------------------------------------------------------
_I = re.IGNORECASE
EMERGENCY = re.compile(
    r"chest pain|can'?t breathe|cannot breathe|difficulty breathing|short(ness)? of breath|"
    r"severe bleeding|bleeding (heavily|a lot)|unconscious|passed out|heart attack|"
    r"\bstroke\b|overdose|suicid|seizure|choking|poison", _I)
OOS_MEDICAL = re.compile(
    r"\b(what|which) (medicine|medication|drug|tablet|pill)s?\b|\bshould i take\b|\bdosage\b|"
    r"\bdiagnos(e|is)\b|\bprescribe\b|\bwhat (do|could|might) i have\b|"
    r"\bis it (serious|cancer)\b|\bhome remed(y|ies)\b", _I)
OOS_OFFTOPIC = re.compile(
    r"\b(weather|joke|stock|cricket|movie|recipe|news|lottery|bitcoin|capital of|"
    r"write (me )?(a|an) (poem|essay|code))\b", _I)
CONFIRM = re.compile(
    r"^(yes|yeah|yep|yup|sure|ok|okay|confirm|confirmed|correct|right|go ahead|please do|"
    r"that'?s right|sounds good|perfect|done)\b", _I)
DENY = re.compile(
    r"^(no|nope|nah|don'?t|cancel|stop|never ?mind|not really|wrong)\b", _I)
GREETING = re.compile(
    r"^(hi|hello|hey|good (morning|afternoon|evening)|namaste|greetings)\b", _I)
MODIFY = re.compile(
    r"\b(actually|instead|rather|change|switch|move|reschedule|make it|swap|update)\b|^no[,.! ]", _I)
BOOKING = re.compile(
    r"\bappointments?\b|\b(book|schedule|reserve)\b|"
    r"\b(want|need|like|wish) to (see|consult|visit|meet)\b|\bsee (a|an|the|dr)\b", _I)
HOURS = re.compile(
    r"\b(hours|opening|opens?|closes?|closing|timings?|working time|business hours)\b|"
    r"\bwhat time (do|does) (you|the clinic)\b", _I)
DIRECTORY = re.compile(
    r"\b(which|what|list|show|tell me)\b.*\b(doctors?|specialists?|specialt(y|ies)|services?|departments?)\b|"
    r"\bdo you (have|offer|provide)\b|\bwho (is|are)\b|"
    r"\bwhen is (dr|doctor)\b|\bis (dr\.?|doctor) \w+ (available|in|there)\b|\bavailab(le|ility)\b", _I)

# Words that mean "look at the conversation" - rules cannot resolve these.
REFERENCE = re.compile(
    r"\b(same (time|day|doctor|one)|that (one|time|day|doctor)|the other( one)?|"
    r"earlier one|later one|him|her)\b", _I)

_EXPLICIT_DATE_CUE = re.compile(r"\d|today|tomorrow|tmrw|tmw|tonight", _I)
_SLOTLESS = {Intent.EMERGENCY, Intent.OUT_OF_SCOPE, Intent.GREETING, Intent.CONFIRM,
             Intent.DENY, Intent.UNKNOWN}


@dataclass
class RuleOutcome:
    result: ParseResult
    escalate: bool                       # True => ask the LLM
    reasons: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
def extract_slots(pre: Preprocessed, gaz: Gazetteer, today: date) -> tuple[Slots, list[str]]:
    """Find doctor/specialty/service/date/time in the text. Returns (slots, warnings)."""
    t = pre.lower
    slots, warnings = Slots(), []

    doc = gaz.find_doctor(t)
    if doc.canonical:
        slots.doctor = doc.canonical
    elif doc.mention:
        warnings.append(f"unknown_doctor:{doc.mention}")
    slots.specialty = gaz.find_specialty(t)
    slots.service = gaz.find_service(t)

    d = dates.resolve_date(t, today)
    if d is not None:
        slots.date = d.isoformat()
    slots.time = dates.resolve_time(t)
    if d is None:
        # "on Saturdays" has no exact date but is still information (hours questions).
        slots.weekday = dates.resolve_weekday(t)
    return slots, warnings


def classify_intent(
    pre: Preprocessed, ctx: ConversationContext, slots: Slots
) -> tuple[Intent, float, list[str]]:
    """Pick an intent + confidence. The list explains any doubt (used to escalate)."""
    t, n = pre.lower, len(pre.tokens)
    has_slots = bool(slots.filled())

    # Safety first: these short-circuit everything else.
    if EMERGENCY.search(t):
        return Intent.EMERGENCY, 0.98, []
    if OOS_MEDICAL.search(t) or OOS_OFFTOPIC.search(t):
        return Intent.OUT_OF_SCOPE, 0.9, []

    # One-word answers are only trusted when they carry no other content.
    if not has_slots and n <= 5:
        if CONFIRM.match(t):
            return Intent.CONFIRM, 0.95, []
        if DENY.match(t):
            return Intent.DENY, 0.95, []
    if not has_slots and n <= 4 and GREETING.match(t):
        return Intent.GREETING, 0.95, []

    cands: list[tuple[Intent, float]] = []
    if MODIFY.search(t):
        cands.append((Intent.MODIFY_BOOKING, 0.92 if has_slots else 0.75))
    if BOOKING.search(t):
        cands.append((Intent.BOOK_APPOINTMENT, 0.92))
    if HOURS.search(t):
        cands.append((Intent.ASK_HOURS, 0.9))
    if DIRECTORY.search(t):
        cands.append((Intent.ASK_DIRECTORY, 0.9))

    # No keyword matched: use the conversation to interpret a bare slot answer.
    if not cands and has_slots:
        has_entity = bool(slots.doctor or slots.specialty or slots.service)
        if ctx.last_intent == Intent.ASK_HOURS and (slots.date or dates.resolve_weekday(t)):
            cands.append((Intent.ASK_HOURS, 0.9))
        elif ctx.last_intent == Intent.ASK_DIRECTORY and has_entity:
            cands.append((Intent.ASK_DIRECTORY, 0.88))
        elif ctx.pending_action == "awaiting_confirmation":
            cands.append((Intent.MODIFY_BOOKING, 0.88))
        elif ctx.last_intent in (Intent.BOOK_APPOINTMENT, Intent.MODIFY_BOOKING):
            cands.append((Intent.BOOK_APPOINTMENT, 0.88))
        elif has_entity:
            cands.append((Intent.ASK_DIRECTORY, 0.7))  # weak guess: "Dr. Rao?"

    if not cands:
        return Intent.UNKNOWN, 0.3, ["unknown_intent"]

    cands.sort(key=lambda c: -c[1])
    intent, conf = cands[0]
    reasons: list[str] = []
    # Two different intents fired with similar strength -> we are guessing.
    if len(cands) > 1 and cands[1][0] != intent and cands[1][1] >= conf - 0.05:
        conf -= 0.25
        reasons.append("intent_conflict")
    return intent, round(conf, 2), reasons


def parse_with_rules(
    pre: Preprocessed, ctx: ConversationContext, gaz: Gazetteer, today: date, threshold: float
) -> RuleOutcome:
    slots, warnings = extract_slots(pre, gaz, today)
    intent, conf, reasons = classify_intent(pre, ctx, slots)

    # Recurring-day questions ("hours on Saturdays?") want a weekday, not a date.
    if intent in (Intent.ASK_HOURS, Intent.ASK_DIRECTORY) and slots.date \
            and not _EXPLICIT_DATE_CUE.search(pre.lower):
        slots.weekday = dates.resolve_weekday(pre.lower)
        slots.date = None

    # Non-task intents carry no slots ("weather today" is not a date the user wants).
    if intent in _SLOTLESS:
        slots, warnings = Slots(), []

    escalate_reasons = list(reasons)
    if intent in (Intent.EMERGENCY, Intent.GREETING, Intent.CONFIRM, Intent.DENY):
        escalate_reasons = []          # never spend an LLM call (or risk an override)
    else:
        if conf < threshold and "unknown_intent" not in escalate_reasons:
            escalate_reasons.append("low_intent_confidence")
        if dates.VAGUE_TIME.search(pre.lower) and not (slots.date or slots.weekday):
            escalate_reasons.append("vague_time")
        if REFERENCE.search(pre.lower):
            escalate_reasons.append("reference_word")
        if intent == Intent.MODIFY_BOOKING and not slots.filled():
            escalate_reasons.append("modify_without_slot")
        if len(pre.tokens) > 25:
            escalate_reasons.append("long_utterance")

    needs_clar = intent == Intent.UNKNOWN
    result = ParseResult(
        intent=intent,
        slots=slots,
        confidence=conf,
        needs_clarification=needs_clar,
        clarification_reason="could_not_understand_request" if needs_clar else None,
        warnings=warnings,
        source="rules",
        raw_text=pre.original,
    )
    return RuleOutcome(result, bool(escalate_reasons), escalate_reasons)
