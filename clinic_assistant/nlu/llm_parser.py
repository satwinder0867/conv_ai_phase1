"""LLM half of the hybrid NLU: ask the LLM for a structured parse.

The model is forced to answer through a tool whose JSON schema mirrors
`ParseResult`. We still re-validate its answer here, because "the API enforced
the schema" is not the same as "the content is sane".
"""
from __future__ import annotations

from datetime import date

from pydantic import ValidationError

from clinic_assistant.config import Settings
from clinic_assistant.llm import prompts
from clinic_assistant.llm.client import LLMParseError
from clinic_assistant.nlu.entities import Gazetteer
from clinic_assistant.nlu.preprocess import Preprocessed
from clinic_assistant.schemas import ConversationContext, Intent, ParseResult, Slots

_NLU_TOOL = prompts.build_nlu_tool()
_NULL_WORDS = {"", "null", "none", "n/a", "na", "unknown", "not specified", "unspecified",
               "no_value", "no value", "not mentioned", "not provided", "not stated", "nil"}


def _null_if_blank(value):
    """Some models answer "" or "null" (a string) instead of a real null."""
    if isinstance(value, str) and value.strip().lower() in _NULL_WORDS:
        return None
    return value


def parse_with_llm(
    pre: Preprocessed,
    ctx: ConversationContext,
    gaz: Gazetteer,
    today: date,
    client,
    settings: Settings,
) -> ParseResult:
    """Call the model and convert its tool arguments into a `ParseResult`.

    Raises LLMUnavailable (network etc.) or LLMParseError (bad shape); the caller
    decides what to do about it (the hybrid engine falls back to rules).
    """
    user_msg = prompts.build_nlu_user_message(pre.clean, ctx, today, gaz)
    raw = client.call_tool(
        model=settings.nlu_model,
        system=prompts.NLU_SYSTEM,
        user=user_msg,
        tool=_NLU_TOOL,
    )
    try:
        intent = Intent(str(raw["intent"]).strip().lower())
        slot_data = raw.get("slots") or {}
        slots = Slots(**{k: _null_if_blank(v) for k, v in slot_data.items()
                         if k in Slots.model_fields})
        result = ParseResult(
            intent=intent,
            slots=slots,
            confidence=min(1.0, max(0.0, float(raw.get("confidence", 0.0)))),
            needs_clarification=bool(raw.get("needs_clarification", False)),
            clarification_reason=raw.get("clarification_reason"),
            source="llm",
            raw_text=pre.original,
        )
    except (KeyError, ValueError, TypeError, ValidationError) as e:
        raise LLMParseError(f"unusable model output: {e}") from e
    return result
