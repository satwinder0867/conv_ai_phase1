"""Entry point for the UI/API: runs one conversation turn through NLU, policy and renderer."""
from __future__ import annotations

import logging
import time
from datetime import date
from typing import Any, Optional

from pydantic import BaseModel, Field

from clinic_assistant.config import Settings, load_settings
from clinic_assistant.dialogue.backend import ClinicBackend
from clinic_assistant.dialogue.memory import InMemoryStore, SessionStore
from clinic_assistant.dialogue.policy import Decision, DialoguePolicy
from clinic_assistant.dialogue.state import DialogueState
from clinic_assistant.llm import templates
from clinic_assistant.schemas import Action, Intent, ParseResult, RenderRequest, RenderResult

log = logging.getLogger(__name__)


def _ms(start: float, end: float) -> float:
    return round((end - start) * 1000, 2)


class TurnResult(BaseModel):
    """Reply for one turn plus a trace (intent, action, state, latency) for logging and evaluation."""

    session_id: str
    user_text: str
    reply: str
    action: Action
    facts: dict[str, Any] = Field(default_factory=dict)
    intent: Intent
    confidence: float
    nlu_source: str
    nlu_warnings: list[str] = Field(default_factory=list)
    phase: str
    slots: dict[str, Any] = Field(default_factory=dict)
    pending_action: Optional[str] = None
    notes: list[str] = Field(default_factory=list)
    used_llm_render: bool = False
    grounded: bool = True
    latency_ms: dict[str, float] = Field(default_factory=dict)


class DialogueManager:
    """Orchestrates a turn: load state -> parse -> decide -> render -> save."""

    def __init__(
        self,
        nlu=None,
        responder=None,
        backend: Optional[ClinicBackend] = None,
        store: Optional[SessionStore] = None,
        settings: Optional[Settings] = None,
        today: Optional[str] = None,
    ):
        """All collaborators are injectable; `today` (ISO date) pins the date for tests and demos."""
        self.settings = settings or load_settings()
        if nlu is None:
            from clinic_assistant.nlu.hybrid import NLUEngine
            nlu = NLUEngine(self.settings)
        if responder is None:
            from clinic_assistant.llm.render import Responder
            responder = Responder(self.settings)
        if backend is None:
            from clinic_assistant.backend import ClinicDB
            backend = ClinicDB(self.settings.directory_path, self.settings.bookings_db_path,
                               today=today)
        self.nlu = nlu
        self.responder = responder
        self.backend = backend
        self.store = store or InMemoryStore()
        self.policy = DialoguePolicy(backend)
        self.today = today

    def get_state(self, session_id: str) -> DialogueState:
        """Saved state for the session, or a fresh one."""
        return self.store.load(session_id) or DialogueState(session_id=session_id)

    def reset(self, session_id: str) -> None:
        """Discard a session's state entirely."""
        self.store.delete(session_id)

    def _today(self) -> date:
        return date.fromisoformat(self.today) if self.today else date.today()

    def handle(self, text: str, session_id: str = "default") -> TurnResult:
        """Process one user message and return the reply. Never raises."""
        t0 = time.perf_counter()
        state = self.get_state(session_id)
        today = self._today()

        try:
            parse = self.nlu.parse(text, state.to_context(today.isoformat()))
        except Exception:
            log.exception("NLU failed")
            parse = ParseResult(needs_clarification=True, clarification_reason="nlu_error",
                                warnings=["nlu_error"], raw_text=text)
        t1 = time.perf_counter()

        try:
            decision = self.policy.decide(state, parse, today, text)
        except Exception:
            log.exception("dialogue policy failed")
            # The policy mutates state in place; reload so a failed turn leaves no partial changes.
            state = self.get_state(session_id)
            decision = Decision(Action.ERROR, {}, ["policy_error"])
        t2 = time.perf_counter()

        try:
            out = self.responder.render(
                RenderRequest(action=decision.action, facts=decision.facts, user_text=text))
        except Exception:
            log.exception("renderer failed")
            out = RenderResult(text=templates.render_template(Action.ERROR, {}, self.settings),
                               warnings=["render_error"])
        t3 = time.perf_counter()

        state.add_turn("user", text)
        state.add_turn("assistant", out.text)
        # Keep the previous intent after an unparseable turn so context survives it.
        if parse.intent != Intent.UNKNOWN:
            state.last_intent = parse.intent
        state.last_action = decision.action
        state.turn_count += 1
        state.touch()
        self.store.save(state)

        return TurnResult(
            session_id=session_id,
            user_text=text,
            reply=out.text,
            action=decision.action,
            facts=decision.facts,
            intent=parse.intent,
            confidence=parse.confidence,
            nlu_source=parse.source,
            nlu_warnings=parse.warnings,
            phase=state.phase.value,
            slots=state.slots.public(),
            pending_action=state.pending_action(),
            notes=decision.notes,
            used_llm_render=out.used_llm,
            grounded=out.grounded,
            latency_ms={"nlu": _ms(t0, t1), "policy": _ms(t1, t2), "render": _ms(t2, t3),
                        "total": _ms(t0, time.perf_counter())},
        )
