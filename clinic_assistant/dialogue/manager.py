"""DialogueManager: the one object the UI/API (Member 4) talks to.

    reply = DialogueManager().handle("Book Dr. Rao on Friday", session_id="abc").reply

One turn:
    load state ─► NLU.parse(text, state.to_context()) ─► policy.decide(state, parse)
       ─► Responder.render(action, facts) ─► update history ─► save state ─► TurnResult

Every stage is guarded: a crash in the NLU, policy, backend or renderer still
produces a polite reply, and a failed turn never saves a half-updated state.
"""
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


class TurnResult(BaseModel):
    """Everything about one turn: the reply for the user plus a trace for
    debugging, the demo video and evaluation (Member 4)."""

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
    latency_ms: dict[str, float] = Field(default_factory=dict)  # nlu, policy, render, total


class DialogueManager:
    def __init__(
        self,
        nlu=None,
        responder=None,
        backend: Optional[ClinicBackend] = None,
        store: Optional[SessionStore] = None,
        settings: Optional[Settings] = None,
        today: Optional[str] = None,
    ):
        """All collaborators are injectable so tests can use fakes.

        today: ISO date to treat as "today" (tests, reproducible demos). None = real date.
        """
        self.settings = settings or load_settings()
        if nlu is None:
            from clinic_assistant.nlu.hybrid import NLUEngine
            nlu = NLUEngine(self.settings)
        if responder is None:
            from clinic_assistant.llm.render import Responder
            responder = Responder(self.settings)
        if backend is None:
            from clinic_assistant.dialogue.backend_stub import DirectoryBackend
            backend = DirectoryBackend(self.settings.directory_path)
        self.nlu = nlu
        self.responder = responder
        self.backend = backend
        self.store = store or InMemoryStore()
        self.policy = DialoguePolicy(backend)
        self.today = today

    # ------------------------------------------------------------ sessions
    def get_state(self, session_id: str) -> DialogueState:
        return self.store.load(session_id) or DialogueState(session_id=session_id)

    def reset(self, session_id: str) -> None:
        self.store.delete(session_id)

    def _today(self) -> date:
        return date.fromisoformat(self.today) if self.today else date.today()

    # ---------------------------------------------------------------- turn
    def handle(self, text: str, session_id: str = "default") -> TurnResult:
        t0 = time.perf_counter()
        state = self.get_state(session_id)
        today = self._today()

        # 1. Understand.
        try:
            parse = self.nlu.parse(text, state.to_context(today.isoformat()))
        except Exception:  # the NLU promises not to raise; be safe anyway
            log.exception("NLU failed")
            parse = ParseResult(needs_clarification=True, clarification_reason="nlu_error",
                                warnings=["nlu_error"], raw_text=text)
        t1 = time.perf_counter()

        # 2. Decide (mutates `state`).
        try:
            decision = self.policy.decide(state, parse, today, text)
        except Exception:
            log.exception("dialogue policy failed")
            state = self.get_state(session_id)      # discard the half-updated copy
            decision = Decision(Action.ERROR, {}, ["policy_error"])
        t2 = time.perf_counter()

        # 3. Speak.
        try:
            out = self.responder.render(
                RenderRequest(action=decision.action, facts=decision.facts, user_text=text))
        except Exception:
            log.exception("renderer failed")
            out = RenderResult(text=templates.render_template(Action.ERROR, {}, self.settings),
                               warnings=["render_error"])
        t3 = time.perf_counter()

        # 4. Remember.
        state.add_turn("user", text)
        state.add_turn("assistant", out.text)
        if parse.intent != Intent.UNKNOWN:      # a garbled turn must not erase context
            state.last_intent = parse.intent
        state.last_action = decision.action
        state.turn_count += 1
        state.touch()
        self.store.save(state)

        ms = lambda a, b: round((b - a) * 1000, 2)  # noqa: E731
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
            latency_ms={"nlu": ms(t0, t1), "policy": ms(t1, t2), "render": ms(t2, t3),
                        "total": ms(t0, time.perf_counter())},
        )
