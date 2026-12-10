"""Client + config tests using fake SDK objects (no network)."""
import json
from types import SimpleNamespace as NS

import pytest

from clinic_assistant.config import load_settings
from clinic_assistant.llm import prompts
from clinic_assistant.llm.client import LLMClient, LLMParseError, LLMUnavailable, simplify_schema, make_client
from clinic_assistant.nlu.hybrid import NLUEngine
from clinic_assistant.schemas import ConversationContext


# ------------------------------ config ----------------------------------
def test_default_provider_is_gemini_and_uses_its_key():
    s = load_settings({"GEMINI_API_KEY": "k"})
    assert s.provider == "gemini" and s.protocol == "openai" and s.api_key == "k"
    assert "generativelanguage" in s.base_url and s.llm_available


def test_provider_switch_changes_url_key_and_models():
    s = load_settings({"LLM_PROVIDER": "groq", "GROQ_API_KEY": "g", "GEMINI_API_KEY": "ignored"})
    assert s.api_key == "g" and "groq" in s.base_url and s.nlu_model == "llama-3.3-70b-versatile"


def test_generic_key_and_model_override_win():
    s = load_settings({"LLM_PROVIDER": "openrouter", "LLM_API_KEY": "x",
                       "OPENROUTER_API_KEY": "y", "NLU_MODEL": "my/model"})
    assert s.api_key == "x" and s.nlu_model == "my/model"


def test_anthropic_protocol():
    assert load_settings({"LLM_PROVIDER": "anthropic"}).protocol == "anthropic"


def test_unknown_provider_rejected():
    with pytest.raises(ValueError):
        load_settings({"LLM_PROVIDER": "nope"})


def test_no_key_or_disabled_means_no_client():
    assert make_client(load_settings({})) is None
    assert make_client(load_settings({"GEMINI_API_KEY": "k", "LLM_ENABLED": "false"})) is None
    assert make_client(load_settings({"GEMINI_API_KEY": "k"})) is not None


def test_empty_temperature_is_omitted():
    assert load_settings({"LLM_TEMPERATURE": ""}).temperature is None


# --------------------------- schema conversion ---------------------------
def test_simplify_schema_removes_null_unions_and_bounds():
    out = simplify_schema(prompts.build_nlu_tool()["input_schema"])
    assert out["properties"]["slots"]["properties"]["date"] == {"type": "string"}
    assert "minimum" not in out["properties"]["confidence"]
    # canonical schema untouched
    assert prompts.build_nlu_tool()["input_schema"]["properties"]["slots"]["properties"]["date"]["type"] == ["string", "null"]


# ------------------------- OpenAI-protocol client ------------------------
def _openai_sdk(message=None, error=None):
    captured = {}

    def create(**kw):
        captured.update(kw)
        if error:
            raise error
        return NS(choices=[NS(message=message)], usage=NS(prompt_tokens=11, completion_tokens=5))

    return NS(chat=NS(completions=NS(create=create))), captured


def _client(sdk):
    return LLMClient(load_settings({"GEMINI_API_KEY": "k"}), sdk=sdk)


TOOL = prompts.build_nlu_tool()


def test_openai_tool_call_roundtrip_and_request_shape():
    args = {"intent": "greeting", "slots": {}, "confidence": 0.9}
    msg = NS(tool_calls=[NS(function=NS(arguments=json.dumps(args)))], content=None)
    sdk, seen = _openai_sdk(msg)
    c = _client(sdk)
    assert c.call_tool(model="m", system="S", user="U", tool=TOOL) == args
    assert seen["tool_choice"] == {"type": "function", "function": {"name": "record_parse"}}
    assert seen["messages"][0] == {"role": "system", "content": "S"}
    assert seen["temperature"] == 0.0
    assert c.calls[0].input_tokens == 11 and c.calls[0].output_tokens == 5 and c.calls[0].ok


@pytest.mark.parametrize("message", [
    NS(tool_calls=None, content="sure!"),                              # no tool call
    NS(tool_calls=[NS(function=NS(arguments="{not json"))], content=None),  # bad JSON
    NS(tool_calls=[NS(function=NS(arguments="[1,2]"))], content=None),      # not an object
])
def test_openai_bad_tool_output_is_parse_error(message):
    sdk, _ = _openai_sdk(message)
    with pytest.raises(LLMParseError):
        _client(sdk).call_tool(model="m", system="S", user="U", tool=TOOL)


def test_openai_text_completion_and_empty_text():
    sdk, _ = _openai_sdk(NS(content="  Hello!  "))
    assert _client(sdk).complete_text(model="m", system="S", user="U") == "Hello!"
    sdk, _ = _openai_sdk(NS(content=None))
    with pytest.raises(LLMParseError):
        _client(sdk).complete_text(model="m", system="S", user="U")


def test_provider_api_error_becomes_llm_unavailable_and_is_logged():
    import openai
    err = openai.APIConnectionError(request=NS(headers={}))
    sdk, _ = _openai_sdk(error=err)
    c = _client(sdk)
    with pytest.raises(LLMUnavailable):
        c.complete_text(model="m", system="S", user="U")
    assert c.calls and not c.calls[0].ok


def test_no_key_is_unavailable():
    c = LLMClient(load_settings({}))
    with pytest.raises(LLMUnavailable):
        c.complete_text(model="m", system="S", user="U")


def test_temperature_omitted_when_empty():
    sdk, seen = _openai_sdk(NS(content="ok"))
    LLMClient(load_settings({"GEMINI_API_KEY": "k", "LLM_TEMPERATURE": ""}), sdk=sdk).complete_text(
        model="m", system="S", user="U")
    assert "temperature" not in seen


# ------------------------- Anthropic-protocol client ---------------------
def test_anthropic_tool_call_roundtrip():
    args = {"intent": "greeting", "slots": {}, "confidence": 0.9}
    resp = NS(content=[NS(type="tool_use", input=args)], usage=NS(input_tokens=7, output_tokens=3))
    sdk = NS(messages=NS(create=lambda **kw: resp))
    c = LLMClient(load_settings({"LLM_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "k"}), sdk=sdk)
    assert c.call_tool(model="m", system="S", user="U", tool=TOOL) == args
    assert c.calls[0].input_tokens == 7


# --------------------- weak-model output is normalised -------------------
def test_blank_string_slots_are_treated_as_null_end_to_end():
    class Fake:
        calls: list = []

        def call_tool(self, **kw):
            return {"intent": "Book_Appointment ", "confidence": 0.8,
                    "slots": {"doctor": "null", "specialty": "", "service": "N/A",
                              "date": "2026-12-09", "time": "None", "weekday": ""}}

    s = load_settings({"LLM_ENABLED": "false"})
    r = NLUEngine(s, client=Fake(), mode="llm").parse("hmm maybe a visit sometime this wednesday", ConversationContext(today="2026-12-07"))
    assert r.intent.value == "book_appointment" and r.slots.filled() == {"date": "2026-12-09"}
    assert r.warnings == []
