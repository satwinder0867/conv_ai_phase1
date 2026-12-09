"""Tests for the HTTP API (clinic_assistant/api). Offline: rules NLU, template replies, fixed date."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from clinic_assistant.api.app import build_dialogue_manager, create_app
from clinic_assistant.api.settings import ApiSettings, load_api_settings
from clinic_assistant.config import load_settings

from .conftest import TODAY


def make_client(**overrides) -> TestClient:
    api = ApiSettings(mode="rules", today=TODAY, **overrides)
    return TestClient(create_app(api, settings=replace(load_settings({"LLM_ENABLED": "false"}), bookings_db_path=Path(":memory:"))))


@pytest.fixture
def client() -> TestClient:
    return make_client()


def say(client: TestClient, message: str, session_id: str = "t1") -> dict:
    r = client.post("/api/chat", json={"session_id": session_id, "message": message})
    assert r.status_code == 200, r.text
    return r.json()


# ---- happy paths -----------------------------------------------------------------------

def test_health_reports_offline_mode_and_fixed_date(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok"
    assert h["clinic"] == "CityCare Clinic"
    assert h["nlu_mode"] == "rules"
    assert h["llm_available"] is False
    assert h["nlu_model"] is None
    assert h["today"] == TODAY
    assert h["session_store"] == "memory"


def test_chat_returns_reply_and_trace(client):
    r = say(client, "Who is the dermatologist?")
    assert "Dr. Vikram Mehta" in r["reply"]
    t = r["trace"]
    assert t["intent"] == "ask_directory"
    assert t["action"] == "answer_directory"
    assert t["nlu_source"] == "rules"
    assert set(t["latency_ms"]) == {"nlu", "policy", "render", "total"}


def test_booking_with_correction_across_requests(client):
    """Use cases 3 and 4 over HTTP: context carries across requests and a correction changes one slot."""
    say(client, "book a cardiologist")
    say(client, "Wednesday")
    r = say(client, "3pm")
    assert r["trace"]["slots"]["time"] == "15:00"
    r = say(client, "actually make it 4pm")
    assert r["trace"]["intent"] == "modify_booking"
    assert r["trace"]["slots"] == {"doctor": "Dr. Anita Rao", "specialty": "Cardiology",
                                   "date": "2026-12-09", "time": "16:00"}
    say(client, "Rahul Verma")
    r = say(client, "98765 43210")
    assert r["trace"]["action"] == "confirm_booking"
    r = say(client, "yes")
    assert r["trace"]["action"] == "booking_confirmed"
    assert "CC-1001" in r["reply"]
    assert "4:00 PM" in r["reply"]


def test_phone_is_masked_in_reply_trace_and_state(client):
    say(client, "book Dr Rao on Wednesday at 3pm")
    say(client, "Rahul Verma")
    r = say(client, "98765 43210")
    assert "9876543210" not in r["reply"] and "98765 43210" not in r["reply"]
    assert r["trace"]["slots"]["phone"] == "******3210"
    state = client.get("/api/sessions/t1/state").json()["state"]
    assert state["slots"]["phone"] == "******3210"
    assert "history" not in state


def test_sessions_are_isolated(client):
    say(client, "book a cardiologist", session_id="alice")
    r = say(client, "Wednesday", session_id="bob")
    assert r["trace"]["slots"]["specialty"] is None
    r = say(client, "Wednesday", session_id="alice")
    assert r["trace"]["slots"]["specialty"] == "Cardiology"


def test_reset_forgets_the_conversation(client):
    say(client, "book a cardiologist")
    assert client.get("/api/sessions/t1/state").json()["state"]["phase"] == "collecting"
    assert client.post("/api/sessions/t1/reset").json() == {"session_id": "t1", "reset": True}
    assert client.get("/api/sessions/t1/state").json()["state"]["phase"] == "idle"


def test_directory_lists_doctors_and_hours(client):
    d = client.get("/api/directory").json()
    assert len(d["doctors"]) == 9
    assert d["hours"]["saturday"] == "09:00-13:00"
    assert d["hours"]["sunday"] is None


def test_web_page_and_assets_are_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert 'src="static/app.js"' in r.text  # relative, so it works behind a proxy prefix
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/style.css").status_code == 200


def test_sqlite_sessions_survive_a_new_app(tmp_path):
    db = str(tmp_path / "sessions.db")
    say(make_client(db_path=db), "book a cardiologist")
    r = say(make_client(db_path=db), "Wednesday")  # a fresh app, as after a restart
    assert r["trace"]["slots"]["specialty"] == "Cardiology"
    assert r["trace"]["slots"]["date"] == "2026-12-09"


# ---- negative and edge inputs ----------------------------------------------------------

@pytest.mark.parametrize("message", ["", "   ", "\n\t"])
def test_blank_message_is_rejected(client, message):
    r = client.post("/api/chat", json={"session_id": "t1", "message": message})
    assert r.status_code == 422
    body = r.json()
    assert body["error"] == "invalid_request"
    assert body["detail"][0]["field"] == "message"


def test_oversized_message_is_rejected_with_413():
    client = make_client(max_message_chars=50)
    r = client.post("/api/chat", json={"session_id": "t1", "message": "x" * 51})
    assert r.status_code == 413
    assert r.json()["error"] == "message_too_long"
    # nothing was processed: the session is still empty
    assert client.get("/api/sessions/t1/state").json()["state"]["turn_count"] == 0


def test_malformed_json_is_rejected(client):
    r = client.post("/api/chat", content="not json", headers={"content-type": "application/json"})
    assert r.status_code == 422
    assert r.json()["error"] == "invalid_request"


@pytest.mark.parametrize("session_id", ["has space", "", "a/b", "x" * 65])
def test_invalid_session_id_is_rejected(client, session_id):
    r = client.post("/api/chat", json={"session_id": session_id, "message": "hi"})
    assert r.status_code == 422


def test_invalid_session_id_in_path_is_rejected(client):
    assert client.get("/api/sessions/bad%20id/state").status_code == 422
    assert client.post("/api/sessions/bad%20id/reset").status_code == 422


def test_emergency_ends_booking_in_progress(client):
    say(client, "book a cardiologist")
    r = say(client, "I have chest pain")
    assert r["trace"]["action"] == "emergency_redirect"
    assert "112" in r["reply"]
    assert r["trace"]["phase"] == "idle"


def test_html_in_message_is_returned_as_plain_text(client):
    r = say(client, "<script>alert(1)</script> who is the dermatologist?")
    assert "<script>" not in r["reply"]


def test_unexpected_error_returns_json_500():
    class Broken:
        backend = None

        def handle(self, *a, **k):
            raise RuntimeError("boom")

    app = create_app(ApiSettings(mode="rules", today=TODAY), dm=Broken())
    r = TestClient(app, raise_server_exceptions=False).post(
        "/api/chat", json={"session_id": "t1", "message": "hi"})
    assert r.status_code == 500
    assert r.json() == {"error": "internal_error", "detail": "Something went wrong. Please try again."}


# ---- settings --------------------------------------------------------------------------

def test_api_settings_from_environment():
    s = load_api_settings({"API_MODE": "Rules", "API_TODAY": TODAY, "API_DB_PATH": "x.db",
                           "API_MAX_MESSAGE_CHARS": "200", "API_ROOT_PATH": "/proxy/8000/"})
    assert (s.mode, s.today, s.db_path, s.max_message_chars, s.root_path) == \
        ("rules", TODAY, "x.db", 200, "/proxy/8000")
    assert load_api_settings({}) == ApiSettings()


@pytest.mark.parametrize("kwargs", [{"mode": "magic"}, {"today": "2026-13-01"},
                                    {"max_message_chars": 0}, {"root_path": "proxy"}])
def test_bad_api_settings_are_refused(kwargs):
    with pytest.raises(ValueError):
        ApiSettings(**kwargs)


def test_rules_mode_switches_the_llm_off_everywhere():
    settings = replace(load_settings({"LLM_ENABLED": "true", "GEMINI_API_KEY": "dummy"}), bookings_db_path=Path(":memory:"))
    dm, used = build_dialogue_manager(ApiSettings(mode="rules"), settings)
    assert used.llm_available is False
    assert dm.responder.settings.llm_available is False
