"""Shared test fixtures. No test here touches the network."""
from __future__ import annotations

import pytest

from clinic_assistant.config import Settings, load_settings
from clinic_assistant.llm.client import LLMError, LLMParseError, LLMUnavailable
from clinic_assistant.nlu.entities import Gazetteer
from clinic_assistant.nlu.hybrid import NLUEngine
from clinic_assistant.schemas import ConversationContext

TODAY = "2026-12-07"  # a Monday: tomorrow=Tue 12-08, Friday=12-11, Saturday=12-12


class FakeClient:
    """Stands in for LLMClient. Returns canned answers, records what it was asked."""

    def __init__(self, tool_result=None, text_result=None, raises: LLMError | None = None):
        self.tool_result = tool_result
        self.text_result = text_result
        self.raises = raises
        self.tool_calls: list[dict] = []
        self.text_calls: list[dict] = []
        self.calls: list = []

    def call_tool(self, **kw):
        self.tool_calls.append(kw)
        if self.raises:
            raise self.raises
        return self.tool_result

    def complete_text(self, **kw):
        self.text_calls.append(kw)
        if self.raises:
            raise self.raises
        return self.text_result


@pytest.fixture
def settings() -> Settings:
    return load_settings({"LLM_ENABLED": "false"})


@pytest.fixture
def gaz(settings) -> Gazetteer:
    return Gazetteer.from_file(settings.directory_path)


@pytest.fixture
def ctx() -> ConversationContext:
    return ConversationContext(today=TODAY)


@pytest.fixture
def rules_engine(settings) -> NLUEngine:
    return NLUEngine(settings=settings, client=None, mode="rules")


def llm_answer(intent="book_appointment", confidence=0.9, **slots):
    base = {"doctor": None, "specialty": None, "service": None,
            "date": None, "time": None, "weekday": None}
    base.update(slots)
    return {"intent": intent, "slots": base, "confidence": confidence}


__all__ = ["FakeClient", "llm_answer", "TODAY", "LLMParseError", "LLMUnavailable"]
