"""Central configuration.

Everything that can differ between your laptop and BITS Prayogshala (provider,
API key, model IDs, timeouts, switches) is read from environment variables here,
and nowhere else. Moving machines then means copying one `.env` file.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

try:  # python-dotenv is optional at runtime; env vars still work without it.
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Supported LLM providers. Gemini, Groq and OpenRouter all speak the OpenAI chat
# protocol, so one adapter (the `openai` SDK + a different base_url) serves all three.
# Model names change often: ALWAYS pin the exact ID you used in .env and the report.
PROVIDERS: dict[str, dict] = {
    "gemini": {
        "protocol": "openai",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_env": "GEMINI_API_KEY",
        "nlu_model": "gemini-flash-latest",
        "render_model": "gemini-flash-latest",
    },
    "groq": {
        "protocol": "openai",
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "nlu_model": "llama-3.3-70b-versatile",
        "render_model": "llama-3.3-70b-versatile",
    },
    "openrouter": {
        "protocol": "openai",
        "base_url": "https://openrouter.ai/api/v1",
        "key_env": "OPENROUTER_API_KEY",
        "nlu_model": "openrouter/free",
        "render_model": "openrouter/free",
    },
    "anthropic": {
        "protocol": "anthropic",
        "base_url": None,
        "key_env": "ANTHROPIC_API_KEY",
        "nlu_model": "claude-haiku-5-5",
        "render_model": "claude-sonnet-5-5",
    },
}
DEFAULT_PROVIDER = "gemini"


def _bool(value: str | None, default: bool) -> bool:
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _optional_float(value: str | None, default: float | None) -> float | None:
    """Unset -> default. Set but empty -> None (parameter omitted from the API call)."""
    if value is None:
        return default
    if value.strip() == "":
        return None
    return float(value)


@dataclass(frozen=True)
class Settings:
    provider: str = DEFAULT_PROVIDER
    protocol: str = "openai"                 # "openai" | "anthropic" (derived from provider)
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    llm_enabled: bool = True
    nlu_model: str = "gemini-flash-latest"
    render_model: str = "gemini-flash-latest"
    temperature: float | None = 0.0
    timeout_s: float = 30.0
    max_retries: int = 2
    rule_confidence_threshold: float = 0.85
    directory_path: Path = PROJECT_ROOT / "data" / "clinic_directory.json"
    bookings_db_path: Path = PROJECT_ROOT / "data" / "bookings.db"
    emergency_number: str = "112"

    @property
    def llm_available(self) -> bool:
        """The LLM path is usable only if switched on AND a key exists."""
        return self.llm_enabled and bool(self.api_key)


def load_settings(env: dict[str, str] | None = None) -> Settings:
    """Build Settings from environment variables (or from a dict, for tests)."""
    e = os.environ if env is None else env
    provider = e.get("LLM_PROVIDER", DEFAULT_PROVIDER).strip().lower()
    if provider not in PROVIDERS:
        raise ValueError(f"LLM_PROVIDER must be one of {sorted(PROVIDERS)}, got {provider!r}")
    p = PROVIDERS[provider]

    directory = Path(e.get("DIRECTORY_PATH", "data/clinic_directory.json"))
    if not directory.is_absolute():
        directory = PROJECT_ROOT / directory
    bookings_db = Path(e.get("BOOKINGS_DB_PATH", "data/bookings.db"))
    if not bookings_db.is_absolute():
        bookings_db = PROJECT_ROOT / bookings_db

    # Key lookup: generic LLM_API_KEY wins, else the provider's usual variable.
    api_key = e.get("LLM_API_KEY") or e.get(p["key_env"]) or None
    return Settings(
        provider=provider,
        protocol=p["protocol"],
        base_url=e.get("LLM_BASE_URL") or p["base_url"],
        api_key=api_key,
        llm_enabled=_bool(e.get("LLM_ENABLED"), True),
        nlu_model=e.get("NLU_MODEL") or p["nlu_model"],
        render_model=e.get("RENDER_MODEL") or p["render_model"],
        temperature=_optional_float(e.get("LLM_TEMPERATURE"), 0.0),
        timeout_s=float(e.get("LLM_TIMEOUT_S", "30")),
        max_retries=int(e.get("LLM_MAX_RETRIES", "2")),
        rule_confidence_threshold=float(e.get("RULE_CONFIDENCE_THRESHOLD", "0.85")),
        directory_path=directory,
        bookings_db_path=bookings_db,
        emergency_number=e.get("EMERGENCY_NUMBER", "112"),
    )
