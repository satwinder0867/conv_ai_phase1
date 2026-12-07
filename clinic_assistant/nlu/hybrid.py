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

import time
from datetime import date
from typing import Optional

from clinic_assistant.config import Settings, load_settings
from clinic_assistant.llm.client import LLMError, make_client
from clinic_assistant.nlu import llm_parser
from clinic_assistant.nlu.entities import Gazetteer
from clinic_assistant.nlu.preprocess import preprocess
from clinic_assistant.nlu.rules import parse_with_rules
from clinic_assistant.nlu.validate import validate
from clinic_assistant.schemas import ConversationContext, Intent, ParseResult, Slots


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

    @staticmethod
    def _merge(rules: ParseResult, llm: ParseResult, suspicious: bool) -> ParseResult:
        """Trust the LLM for intent; fill slots it left empty from the rules.

        Rule slots are exact (regex/dictionary), so where the LLM said null but
        the rules found a value, the rule value wins. Where both have a value
        and they disagree, the LLM value stays (it saw the conversation context)
        - validate() will still reject it if it is not a real directory entry.
        """
        merged = llm.slots.model_copy()
        used_rule_slot = False
        for field in Slots.model_fields:
            if getattr(merged, field) is None and getattr(rules.slots, field) is not None:
                setattr(merged, field, getattr(rules.slots, field))
                used_rule_slot = True
        llm.slots = merged
        llm.warnings = list(dict.fromkeys(rules.warnings + llm.warnings))
        llm.source = "hybrid" if used_rule_slot else "llm"
        if suspicious:
            llm.confidence = min(llm.confidence, 0.6)
        return llm
