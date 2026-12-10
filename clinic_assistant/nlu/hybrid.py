"""The NLU entry point: `NLUEngine.parse(text, context) -> ParseResult`.

Routing logic (this is the hybrid design):

    text -> preprocess --unusable--> UNKNOWN (ask to rephrase)
              |
              v
           rules --confident & nothing odd--> validate --> result   (no LLM call)
              |
          escalate
              v
           LLM --ok--> merge with rules --> validate --> result      (source = llm/hybrid)
              |
          LLMError (no key, timeout, bad JSON...)
              v
          rules result, flagged --> validate --> result              (source = fallback)
"""
from __future__ import annotations

import re
import time
from datetime import date
from typing import Optional

from clinic_assistant.config import Settings, load_settings
from clinic_assistant.llm.client import LLMError, make_client
from clinic_assistant.nlu import llm_parser
from clinic_assistant.nlu.dates import WEEKDAYS
from clinic_assistant.nlu.entities import Gazetteer
from clinic_assistant.nlu.preprocess import preprocess
from clinic_assistant.nlu.rules import REFERENCE, parse_with_rules
from clinic_assistant.nlu.validate import validate
from clinic_assistant.schemas import ConversationContext, Intent, ParseResult, Slots


# Cues that a message states a date or time; without one, an LLM date/time is a guess.
_TIME_EXPR = re.compile(
    r"\b\d{1,2}\s*(am|pm)\b|\b\d{1,2}[:.]\d{2}\b(\s*(am|pm))?|\bat\s+\d{1,2}\b", re.IGNORECASE)
_TIME_CUE = re.compile(
    _TIME_EXPR.pattern + r"|\b(noon|midday|midnight|o'?clock|half past|quarter)\b", re.IGNORECASE)
_WEEKDAY_WORD = re.compile(r"\b(mon|tues?|wed(nes)?|thu(rs)?|fri|sat(ur)?|sun)(day)?s?\b", re.IGNORECASE)
_DATE_CUE = re.compile(
    r"\d|\b(today|tomorrow|tmrw|tmw|tonight|yesterday|next|this|coming|week|weekend|month|"
    r"day after|day before|same day)\b|" + _WEEKDAY_WORD.pattern + "|"
    r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\b(?=\s*\d)", re.IGNORECASE)
# A date cue that names no particular day: the LLM's exact date would be a guess.
_VAGUE_DATE = re.compile(r"\b(sometime|some time|next week|this week|weekend|next month|soon|later)\b",
                         re.IGNORECASE)
_EXACT_DAY = re.compile(r"\d|\b(today|tomorrow|tmrw|tmw|tonight|yesterday|day after|day before|same day)\b|"
                        + _WEEKDAY_WORD.pattern, re.IGNORECASE)
_LONG_NUMBER = re.compile(r"\+?\d[\d ]{6,}\d")
_FILLER = set("""a an the i me my we our you to for with on at in of and or please can could would
will like want need get book booking schedule appointment appointments make it is be some time
slot visit see consult doctor dr hi hello ok okay yes no just also any available availability
name first second third last one that other change move switch update actually instead rather
reschedule date day there here go ahead sure thanks thank
""".split())
# Intents that carry no booking details: any slot the LLM attaches to them is noise.
_SLOTLESS = {Intent.GREETING, Intent.CONFIRM, Intent.DENY, Intent.OUT_OF_SCOPE,
             Intent.EMERGENCY, Intent.UNKNOWN}
_CLARIFY_OVERRIDE = 0.7


def _content_words(text: str) -> bool:
    """True when the message has words beyond booking filler and dates/times, e.g. a symptom."""
    words = re.findall(r"[a-z]{3,}", text.lower())
    return any(w not in _FILLER and not _DATE_CUE.fullmatch(w) for w in words)


class NLUEngine:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        client=None,
        gazetteer: Optional[Gazetteer] = None,
        mode: str = "hybrid",
    ):
        """mode: 'hybrid' (default) | 'rules' (never call the LLM) | 'llm' (always call it).

        'rules' and 'llm' exist so the evaluation script can compare all three.
        """
        self.settings = settings or load_settings()
        self.gaz = gazetteer or Gazetteer.from_file(self.settings.directory_path)
        self.client = client if client is not None else make_client(self.settings)
        self.mode = mode

    # ------------------------------------------------------------------
    def parse(self, text: str, context: Optional[ConversationContext] = None) -> ParseResult:
        start = time.perf_counter()
        ctx = context or ConversationContext()
        today = date.fromisoformat(ctx.today) if ctx.today else date.today()

        result = self._route(text, ctx, today)
        result = validate(result, self.gaz, today)
        result.latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return result

    # ------------------------------------------------------------------
    def _route(self, text: str, ctx: ConversationContext, today: date) -> ParseResult:
        pre = preprocess(text)

        # Gate 1: nothing to parse.
        if not pre.usable:
            reason = "empty_input" if pre.is_empty else "unintelligible_input"
            return ParseResult(
                intent=Intent.UNKNOWN, confidence=0.0, needs_clarification=True,
                clarification_reason=reason, source="rules", raw_text=pre.original,
            )

        outcome = parse_with_rules(
            pre, ctx, self.gaz, today, self.settings.rule_confidence_threshold
        )
        rules = outcome.result
        if pre.truncated:
            rules.warnings.append("input_truncated")
        if pre.suspicious:
            rules.warnings.append("possible_prompt_injection")

        # Emergencies are decided by rules only - safety must not depend on a model.
        if rules.intent == Intent.EMERGENCY:
            return rules

        if self.mode == "rules":
            return rules
        wants_llm = outcome.escalate or self.mode == "llm"
        if not wants_llm:
            return rules

        # Gate 2: need the LLM - is it available?
        if self.client is None:  # make_client() returns None when disabled / no key
            return self._fallback(rules, "llm_not_configured")
        try:
            llm = llm_parser.parse_with_llm(
                pre, ctx, self.gaz, today, self.client, self.settings
            )
        except LLMError as e:
            return self._fallback(rules, f"llm_failed:{type(e).__name__}")

        llm = self._ground(llm, rules, pre.lower)
        return self._merge(rules, llm, pre.suspicious)

    # ------------------------------------------------------------------
    def _fallback(self, rules: ParseResult, why: str) -> ParseResult:
        """LLM wanted but unavailable: keep the rule answer, mark it, and be honest
        about doubt by asking the user to clarify when confidence is low."""
        rules.source = "fallback"
        rules.warnings.append(why)
        if rules.confidence < self.settings.rule_confidence_threshold:
            rules.needs_clarification = True
            rules.clarification_reason = rules.clarification_reason or "low_confidence_no_llm"
        return rules

    def _ground(self, llm: ParseResult, rules: ParseResult, text: str) -> ParseResult:
        """Drop LLM slots the user's message does not support.

        Models tend to copy values from the conversation state or fill gaps with
        plausible defaults (today, 10:00, a general consultation). A slot is kept
        only when the rules found it too, the message refers back to the
        conversation ("same time", "her"), or the message carries a cue for it.
        """
        s, r = llm.slots, rules.slots
        refers = REFERENCE.search(text) is not None
        text = _LONG_NUMBER.sub(" ", text)     # a phone number is not a date or a time
        dropped: list[str] = []

        def drop(field: str) -> None:
            if getattr(s, field) is not None and getattr(r, field) is None:
                setattr(s, field, None)
                dropped.append(field)

        if s.doctor and not self.gaz.canonical_doctor(s.doctor):
            # A specialty in the doctor field ("Cardiology") is moved where it belongs.
            specialty = self.gaz.canonical_specialty(s.doctor)
            if specialty and not s.specialty:
                s.specialty = specialty
            mentioned = s.doctor.lower().split()[-1] in text
            if specialty or not mentioned:
                drop("doctor")
        if s.doctor and not refers:
            canon = self.gaz.canonical_doctor(s.doctor)
            if canon and self.gaz.find_doctor(text).canonical != canon:
                drop("doctor")
        if llm.intent in _SLOTLESS and not refers:
            for field in Slots.model_fields:
                drop(field)
        dated = _TIME_EXPR.sub(" ", text)    # "3pm" is a time, not a date
        if not refers and (not _DATE_CUE.search(dated)
                           or _VAGUE_DATE.search(text) and not _EXACT_DAY.search(dated)):
            drop("date")
        if not refers and not _TIME_CUE.search(text):
            drop("time")
        if s.weekday:
            # The weekday slot is for hours questions ("on Saturdays"); elsewhere it duplicates the date.
            wd = s.weekday.strip().lower().rstrip("s")
            if wd in WEEKDAYS and _WEEKDAY_WORD.search(text) and llm.intent == Intent.ASK_HOURS \
                    and not r.date:
                drop("date")
            else:
                drop("weekday")
        if not refers:
            drop("service")
        if s.specialty and not r.specialty:
            doctor = r.doctor or s.doctor
            canon_doc = self.gaz.canonical_doctor(doctor) if doctor else None
            named_unknown = any(w.startswith("unknown_doctor") for w in rules.warnings)
            if canon_doc or named_unknown or not refers and not _content_words(text):
                drop("specialty")       # the doctor decides it, or nothing in the text names it
        if dropped:
            llm.warnings.append(f"ungrounded_llm_slots:{','.join(dropped)}")

        # Missing booking details are the dialogue manager's job to ask for, not a reason
        # to send a confidently classified message back as "please rephrase".
        if llm.needs_clarification and llm.intent not in (Intent.UNKNOWN, Intent.OUT_OF_SCOPE) \
                and llm.confidence >= _CLARIFY_OVERRIDE:
            llm.needs_clarification = False
            llm.clarification_reason = None
        return llm

    @staticmethod
    def _merge(rules: ParseResult, llm: ParseResult, suspicious: bool) -> ParseResult:
        """Trust the LLM for intent; take every slot the rules found from the rules.

        Rule slots are exact matches of what the user typed (regex/dictionary), so
        they win over the LLM's reading; the LLM fills only what the rules could
        not resolve, such as "next week" or "same day". validate() still rejects
        anything that is not a real directory entry.
        """
        merged = llm.slots.model_copy()
        used_rule_slot = False
        for field in Slots.model_fields:
            value = getattr(rules.slots, field)
            if value is not None:
                if getattr(merged, field) != value:
                    used_rule_slot = True
                setattr(merged, field, value)
        llm.slots = merged
        llm.warnings = list(dict.fromkeys(rules.warnings + llm.warnings))
        llm.source = "hybrid" if used_rule_slot else "llm"
        if suspicious:
            llm.confidence = min(llm.confidence, 0.6)
        return llm
