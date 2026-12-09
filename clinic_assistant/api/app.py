"""FastAPI app: the dialogue manager behind a small JSON API.

Endpoints (all under /api):
    GET  /api/health                       which mode, model and date the server runs with
    POST /api/chat                         one user turn -> reply + trace
    POST /api/sessions/{session_id}/reset  forget a conversation
    GET  /api/sessions/{session_id}/state  what the assistant remembers (phone masked)
    GET  /api/directory                    doctors, specialties and opening hours
    GET  /                                 the web chat page (web/index.html); assets under /static

One DialogueManager is built when the app is created and shared by all requests; each
conversation is isolated by its session id. The manager never raises, so the error handlers
here only cover bad requests and failures in this layer.
"""
from __future__ import annotations

import logging
from dataclasses import replace
from datetime import date
from typing import Optional

from fastapi import FastAPI, Path, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from clinic_assistant.api.models import (
    SESSION_ID_PATTERN, ChatRequest, ChatResponse, DirectoryResponse, ErrorResponse,
    HealthResponse, ResetResponse, StateResponse, TurnTrace,
)
from clinic_assistant.api.settings import ApiSettings, load_api_settings
from clinic_assistant.config import PROJECT_ROOT, Settings, load_settings
from clinic_assistant.dialogue import DialogueManager
from clinic_assistant.dialogue.memory import InMemoryStore, SQLiteStore

log = logging.getLogger(__name__)

WEB_DIR = PROJECT_ROOT / "web"
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
SessionId = Path(pattern=SESSION_ID_PATTERN)


def build_dialogue_manager(api: ApiSettings, settings: Settings) -> tuple[DialogueManager, Settings]:
    """Wire NLU, renderer, store and backend the same way scripts/chat.py does."""
    from clinic_assistant.llm.render import Responder
    from clinic_assistant.nlu.hybrid import NLUEngine

    if api.mode == "rules":
        # Rules mode must make no network calls: switch the LLM off for the renderer too.
        settings = replace(settings, llm_enabled=False)
    nlu = NLUEngine(settings, mode=api.mode)
    responder = Responder(settings)
    store = SQLiteStore(api.db_path) if api.db_path else InMemoryStore()
    dm = DialogueManager(nlu=nlu, responder=responder, settings=settings, store=store,
                         today=api.today)
    return dm, settings


def create_app(api: Optional[ApiSettings] = None, settings: Optional[Settings] = None,
               dm: Optional[DialogueManager] = None) -> FastAPI:
    """Build the app. Tests pass their own `dm`; otherwise one is built from the settings."""
    api = api or load_api_settings()
    settings = settings or load_settings()
    if dm is None:
        dm, settings = build_dialogue_manager(api, settings)

    app = FastAPI(title="CityCare Clinic Assistant API", version="1.0.0",
                  root_path=api.root_path)
    app.state.dm = dm
    app.state.api = api
    app.state.settings = settings

    # ---- error handling: always JSON, never a stack trace -------------------------------
    @app.exception_handler(RequestValidationError)
    async def bad_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        problems = [{"field": ".".join(str(p) for p in e.get("loc", ())[1:]), "problem": e.get("msg")}
                    for e in exc.errors()]
        return JSONResponse(status_code=422,
                            content=ErrorResponse(error="invalid_request", detail=problems).model_dump())

    @app.exception_handler(Exception)
    async def server_error(request: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled error on %s", request.url.path)
        return JSONResponse(status_code=500,
                            content=ErrorResponse(error="internal_error",
                                                  detail="Something went wrong. Please try again.").model_dump())

    # ---- endpoints ----------------------------------------------------------------------
    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        s: Settings = app.state.settings
        llm_on = s.llm_available and api.mode != "rules"
        return HealthResponse(
            clinic=app.state.dm.backend.clinic_name(),
            nlu_mode=api.mode,
            llm_available=llm_on,
            provider=s.provider,
            nlu_model=s.nlu_model if llm_on else None,
            render_model=s.render_model if llm_on else None,
            today=api.today or date.today().isoformat(),
            session_store="sqlite" if api.db_path else "memory",
            max_message_chars=api.max_message_chars,
        )

    @app.post("/api/chat", response_model=ChatResponse,
              responses={413: {"model": ErrorResponse}, 422: {"model": ErrorResponse}})
    def chat(req: ChatRequest):
        if len(req.message) > api.max_message_chars:
            return JSONResponse(status_code=413, content=ErrorResponse(
                error="message_too_long",
                detail=f"Messages can be at most {api.max_message_chars} characters.").model_dump())
        turn = app.state.dm.handle(req.message, session_id=req.session_id)
        log.info("session=%s intent=%s action=%s phase=%s total_ms=%s", turn.session_id,
                 turn.intent.value, turn.action.value, turn.phase, turn.latency_ms.get("total"))
        return ChatResponse(
            session_id=turn.session_id,
            reply=turn.reply,
            trace=TurnTrace(
                intent=turn.intent.value, confidence=turn.confidence, nlu_source=turn.nlu_source,
                nlu_warnings=turn.nlu_warnings, action=turn.action.value, phase=turn.phase,
                pending_action=turn.pending_action, slots=turn.slots, notes=turn.notes,
                used_llm_render=turn.used_llm_render, grounded=turn.grounded,
                latency_ms=turn.latency_ms,
            ),
        )

    @app.post("/api/sessions/{session_id}/reset", response_model=ResetResponse)
    def reset(session_id: str = SessionId) -> ResetResponse:
        app.state.dm.reset(session_id)
        return ResetResponse(session_id=session_id)

    @app.get("/api/sessions/{session_id}/state", response_model=StateResponse)
    def state(session_id: str = SessionId) -> StateResponse:
        st = app.state.dm.get_state(session_id)
        return StateResponse(session_id=session_id, state=st.redacted())

    @app.get("/api/directory", response_model=DirectoryResponse)
    def directory() -> DirectoryResponse:
        backend = app.state.dm.backend
        return DirectoryResponse(clinic=backend.clinic_name(), doctors=backend.directory(),
                                 hours={d: backend.hours(d) for d in WEEKDAYS})

    # ---- web UI -------------------------------------------------------------------------
    # The page uses relative URLs only ("api/chat", "static/app.js"), so it also works when
    # the whole app sits under a proxy prefix such as /proxy/8000/ on Prayogshala.
    if WEB_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

        @app.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(WEB_DIR / "index.html")

    return app
