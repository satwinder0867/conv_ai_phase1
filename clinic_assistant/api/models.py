"""Request and response bodies of the HTTP API.

The response carries the reply plus a trace of how it was produced, so the web UI can show
the pipeline and the evaluation can score it. Facts from the policy are not exposed: the UI
does not need them, and leaving them out keeps the response small. The phone number is masked
in every field that can hold it.
"""
from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator

SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


class ChatRequest(BaseModel):
    session_id: str = Field(pattern=SESSION_ID_PATTERN,
                            description="Chosen by the client; letters, digits, _ and -")
    message: str = Field(description="What the user typed")

    @field_validator("message")
    @classmethod
    def not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("message must not be empty")
        return v


class TurnTrace(BaseModel):
    intent: str
    confidence: float
    nlu_source: str
    nlu_warnings: list[str] = Field(default_factory=list)
    action: str
    phase: str
    pending_action: Optional[str] = None
    slots: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    used_llm_render: bool = False
    grounded: bool = True
    latency_ms: dict[str, float] = Field(default_factory=dict)


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    trace: TurnTrace


class StateResponse(BaseModel):
    session_id: str
    state: dict[str, Any]


class ResetResponse(BaseModel):
    session_id: str
    reset: bool = True


class HealthResponse(BaseModel):
    status: str = "ok"
    clinic: str
    nlu_mode: str
    llm_available: bool
    provider: str
    nlu_model: Optional[str] = None
    render_model: Optional[str] = None
    today: str
    session_store: str
    max_message_chars: int


class DirectoryResponse(BaseModel):
    clinic: str
    doctors: list[dict[str, Any]]
    hours: dict[str, Optional[str]]


class ErrorResponse(BaseModel):
    error: str
    detail: Any = None
