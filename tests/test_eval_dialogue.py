"""Tests for scripts/eval_dialogue.py and the scenario file it runs."""
from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path

import pytest

from clinic_assistant.api.settings import ApiSettings
from clinic_assistant.config import load_settings

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("eval_dialogue", ROOT / "scripts" / "eval_dialogue.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

SCENARIOS = ev.load_scenarios(ev.SCENARIOS)


def test_scenario_file_is_well_formed():
    ids = [s["id"] for s in SCENARIOS]
    assert len(ids) == len(set(ids)), "scenario ids must be unique"
    assert sum(s["kind"] == "use_case" for s in SCENARIOS) >= 5
    assert sum(s["kind"] == "edge" for s in SCENARIOS) >= 2
    for s in SCENARIOS:
        assert s["kind"] in {"use_case", "edge", "known_defect"}
        assert s["turns"] and all("user" in t and "action" in t for t in s["turns"])


@pytest.mark.parametrize("scenario", [s for s in SCENARIOS if s["kind"] != "known_defect"],
                         ids=lambda s: s["id"])
def test_use_case_and_edge_scenarios_pass_offline(scenario):
    api = ApiSettings(mode="rules", today=ev.TODAY)
    run = ev.run_scenario(scenario, api, replace(load_settings({"LLM_ENABLED": "false"}), bookings_db_path=Path(":memory:")), run=1)
    problems = [(t["turn"], t["problems"]) for t in run["turns"] if t["problems"]]
    assert run["success"], problems


def test_check_turn_reports_each_kind_of_mismatch():
    res = {"reply": "Booked, ref CC-1001",
           "trace": {"action": "booking_confirmed", "phase": "booked", "slots": {"time": "15:00"}}}
    ok = ev.check_turn({"action": ["booking_confirmed"], "slots": {"time": "15:00"},
                        "reply_has": ["cc-1001"], "phase": "booked"}, res)
    assert ok["action_ok"] and ok["phase_ok"] and not ok["problems"]
    bad = ev.check_turn({"action": "confirm_booking", "slots": {"time": "16:00"},
                         "reply_has": ["4:00 PM"], "phase": "idle"}, res)
    assert len(bad["problems"]) == 4
    assert (bad["slot_hits"], bad["reply_hits"]) == (0, 0)


def test_percentile_nearest_rank():
    assert ev.percentile([], 50) == 0.0
    assert ev.percentile([5.0], 95) == 5.0
    values = [float(x) for x in range(1, 101)]
    assert ev.percentile(values, 50) == 50.0
    assert ev.percentile(values, 95) == 95.0
