"""Provider-neutral LLM client.

All network access in the project goes through this one class, so that:
  * the rest of the code never imports an LLM SDK (rules-only mode works without one),
  * switching provider (Gemini / Groq / OpenRouter / Anthropic) is a `.env` change,
  * every failure becomes one of our own exceptions (`LLMError` family),
  * every call is logged (latency, tokens) for the evaluation chapter,
  * tests can swap in a fake client with the same two methods.

Two wire protocols are supported:
  * "openai"    - chat.completions + function calling. Used by Gemini (via its
                  OpenAI-compatible endpoint), Groq and OpenRouter.
  * "anthropic" - the Anthropic Messages API with tool use.
"""
from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass
from typing import Any, Optional

from clinic_assistant.config import Settings

# Reasoning-capable models can spend part of the budget "thinking"; keep headroom
# so the visible answer is not cut off to nothing.
TOOL_MAX_TOKENS = 1024
TEXT_MAX_TOKENS = 600


class LLMError(Exception):
    """Base class: anything that goes wrong talking to the model."""


class LLMUnavailable(LLMError):
    """No key, no network, timeout, rate limit, server error."""


class LLMParseError(LLMError):
    """The model answered, but not in the shape we asked for."""


@dataclass
class CallRecord:
    purpose: str
    model: str
    latency_ms: float
    input_tokens: Optional[int]
    output_tokens: Optional[int]
    ok: bool


def simplify_schema(schema: Any) -> Any:
    """Make a JSON Schema acceptable to stricter OpenAI-compatible servers.

    * `{"type": ["string", "null"]}` -> `{"type": "string"}` (the model may still
      answer null; llm_parser accepts it).
    * `minimum` / `maximum` are dropped (we clamp confidence ourselves).
    Returns a copy; the canonical schema in prompts.py is untouched.
    """
    s = copy.deepcopy(schema)

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            t = node.get("type")
            if isinstance(t, list):
                non_null = [x for x in t if x != "null"]
                node["type"] = non_null[0] if non_null else "string"
            node.pop("minimum", None)
            node.pop("maximum", None)
            for k, v in list(node.items()):
                node[k] = walk(v)
        elif isinstance(node, list):
            return [walk(x) for x in node]
        return node

    return walk(s)


class LLMClient:
    def __init__(self, settings: Settings, sdk: Any = None):
        self.settings = settings
        self._sdk = sdk
        self.calls: list[CallRecord] = []

    # -- SDK construction (lazy) ------------------------------------------
    def _client(self) -> Any:
        if self._sdk is not None:
            return self._sdk
        s = self.settings
        if not s.api_key:
            raise LLMUnavailable(f"no API key configured for provider {s.provider!r}")
        try:
            if s.protocol == "anthropic":
                import anthropic

                self._sdk = anthropic.Anthropic(
                    api_key=s.api_key, timeout=s.timeout_s, max_retries=s.max_retries)
            else:
                import openai

                self._sdk = openai.OpenAI(
                    api_key=s.api_key, base_url=s.base_url,
                    timeout=s.timeout_s, max_retries=s.max_retries)  # SDK backs off on 429/5xx
        except ImportError as e:
            pkg = "anthropic" if s.protocol == "anthropic" else "openai"
            raise LLMUnavailable(f"the '{pkg}' package is not installed") from e
        return self._sdk

    def _api_errors(self) -> tuple[type[BaseException], ...]:
        """SDK exception base class, to turn provider errors into LLMUnavailable."""
        try:
            if self.settings.protocol == "anthropic":
                import anthropic

                return (anthropic.APIError,)
            import openai

            return (openai.OpenAIError,)
        except ImportError:  # pragma: no cover
            return (RuntimeError,)

    def _log(self, purpose: str, model: str, start: float, usage: Any, ok: bool) -> None:
        def pick(*names: str) -> Optional[int]:
            for n in names:
                v = getattr(usage, n, None)
                if v is not None:
                    return v
            return None

        self.calls.append(CallRecord(
            purpose=purpose,
            model=model,
            latency_ms=(time.perf_counter() - start) * 1000,
            input_tokens=pick("input_tokens", "prompt_tokens"),
            output_tokens=pick("output_tokens", "completion_tokens"),
            ok=ok,
        ))

    def _request(self, purpose: str, model: str, send) -> Any:
        """Run `send(sdk)`; time it, log it, and convert SDK errors."""
        start = time.perf_counter()
        try:
            resp = send(self._client())
        except LLMError:
            self._log(purpose, model, start, None, ok=False)
            raise
        except self._api_errors() as e:
            self._log(purpose, model, start, None, ok=False)
            raise LLMUnavailable(f"{type(e).__name__}: {e}") from e
        self._log(purpose, model, start, getattr(resp, "usage", None), ok=True)
        return resp

    # -- the two operations the project needs -------------------------------
    def call_tool(
        self, *, model: str, system: str, user: str, tool: dict,
        max_tokens: int = TOOL_MAX_TOKENS,
    ) -> dict:
        """Force the model to answer by calling `tool`; return its JSON arguments.

        `tool` uses the neutral shape {"name", "description", "input_schema"}.
        Forcing a tool call makes the server steer the output to our JSON schema,
        far more reliable than asking for JSON in prose.
        """
        temp = self.settings.temperature
        if self.settings.protocol == "anthropic":
            kwargs: dict[str, Any] = dict(
                model=model, max_tokens=max_tokens, system=system,
                messages=[{"role": "user", "content": user}],
                tools=[tool], tool_choice={"type": "tool", "name": tool["name"]})
            if temp is not None:
                kwargs["temperature"] = temp
            resp = self._request("nlu", model, lambda sdk: sdk.messages.create(**kwargs))
            for block in resp.content:
                if getattr(block, "type", None) == "tool_use" and isinstance(block.input, dict):
                    return block.input
            raise LLMParseError("model returned no tool call")

        kwargs = dict(
            model=model, max_tokens=max_tokens,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            tools=[{"type": "function", "function": {
                "name": tool["name"], "description": tool.get("description", ""),
                "parameters": simplify_schema(tool["input_schema"])}}],
            tool_choice={"type": "function", "function": {"name": tool["name"]}})
        if temp is not None:
            kwargs["temperature"] = temp
        resp = self._request("nlu", model, lambda sdk: sdk.chat.completions.create(**kwargs))
        try:
            calls = resp.choices[0].message.tool_calls or []
            if not calls:
                raise LLMParseError("model returned no tool call")
            args = json.loads(calls[0].function.arguments)
        except (IndexError, AttributeError, json.JSONDecodeError, TypeError) as e:
            raise LLMParseError(f"unreadable tool call: {e}") from e
        if not isinstance(args, dict):
            raise LLMParseError("tool arguments are not a JSON object")
        return args

    def complete_text(
        self, *, model: str, system: str, user: str, max_tokens: int = TEXT_MAX_TOKENS
    ) -> str:
        """Plain text completion (used for response generation)."""
        temp = self.settings.temperature
        if self.settings.protocol == "anthropic":
            kwargs: dict[str, Any] = dict(
                model=model, max_tokens=max_tokens, system=system,
                messages=[{"role": "user", "content": user}])
            if temp is not None:
                kwargs["temperature"] = temp
            resp = self._request("render", model, lambda sdk: sdk.messages.create(**kwargs))
            text = "".join(
                b.text for b in resp.content if getattr(b, "type", None) == "text").strip()
        else:
            kwargs = dict(
                model=model, max_tokens=max_tokens,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}])
            if temp is not None:
                kwargs["temperature"] = temp
            resp = self._request("render", model, lambda sdk: sdk.chat.completions.create(**kwargs))
            try:
                text = (resp.choices[0].message.content or "").strip()
            except (IndexError, AttributeError) as e:
                raise LLMParseError(f"unreadable completion: {e}") from e
        if not text:
            raise LLMParseError("model returned empty text")
        return text


def make_client(settings: Settings) -> Optional[LLMClient]:
    """Return a client if the LLM path is switched on and configured, else None."""
    return LLMClient(settings) if settings.llm_available else None
