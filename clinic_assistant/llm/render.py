"""Response generation: turn (action, facts) into text the user reads.

Flow of `Responder.render`:
  1. Always build the deterministic template reply first (the safe answer).
  2. Safety-critical actions, or LLM unavailable  -> return the template.
  3. Otherwise ask the LLM to phrase it naturally, using only the facts.
  4. Run the grounding check. Pass -> use the LLM text. Fail -> use the template.
Any LLM failure also falls back to the template, so the user always gets a reply.
"""
from __future__ import annotations

import time
from typing import Optional

from clinic_assistant.config import Settings, load_settings
from clinic_assistant.llm import grounding, prompts, templates
from clinic_assistant.llm.client import LLMError, make_client
from clinic_assistant.schemas import Action, RenderRequest, RenderResult

# Never let a model improvise these.
TEMPLATE_ONLY = {Action.EMERGENCY_REDIRECT, Action.ERROR}


class Responder:
    def __init__(self, settings: Optional[Settings] = None, client=None):
        self.settings = settings or load_settings()
        self.client = client if client is not None else make_client(self.settings)

    def render(self, req: RenderRequest) -> RenderResult:
        start = time.perf_counter()
        fallback_text = templates.render_template(req.action, req.facts, self.settings)

        def done(text: str, **kw) -> RenderResult:
            return RenderResult(
                text=text, latency_ms=round((time.perf_counter() - start) * 1000, 2), **kw
            )

        if req.action in TEMPLATE_ONLY or self.client is None:
            return done(fallback_text)

        try:
            display = templates.build_display_map(req.facts)
            text = self.client.complete_text(
                model=self.settings.render_model,
                system=prompts.RENDER_SYSTEM,
                user=prompts.build_render_user_message(req, display),
            )
        except LLMError as e:
            return done(fallback_text, warnings=[f"llm_failed:{type(e).__name__}"])

        violations = grounding.find_violations(text, req.facts) + \
            grounding.question_violations(text, req.action.value, req.facts)
        if violations:
            return done(fallback_text, grounded=False, warnings=violations)
        return done(text, used_llm=True)
