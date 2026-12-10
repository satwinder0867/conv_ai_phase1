"""End-to-end evaluation of the assistant through its HTTP API.

    python scripts/eval_dialogue.py --mode rules --repeats 3            # offline, reproducible
    python scripts/eval_dialogue.py --mode hybrid --repeats 3           # needs an LLM key in .env
    python scripts/eval_dialogue.py --mode rules --markdown docs/evaluation.md --show-failures

Each scenario in data/dialogue_scenarios.jsonl is a whole conversation with the expected
dialogue action for every turn, plus optional expected slots, phase and reply phrases. Every
scenario run gets a fresh app (fresh backend and session), so bookings made by one run can't
make a slot busy for the next. Requests go through the real FastAPI stack (in-process
TestClient), so validation, serialisation and masking are measured too.

Metrics, and why they fit a booking assistant:
  task success      share of scenario runs where every turn met every expectation; the
                    user only gets an outcome they can act on if the whole flow is right
  action accuracy   share of turns where the dialogue manager chose the expected action;
                    finds the turn where a conversation goes wrong
  slot accuracy     share of expected slot values that matched; a booking with the wrong
                    date or doctor is worse than no booking
  reply checks      share of required phrases (doctor, time, reference) present in replies
                    ("a|b" accepts either wording, as the LLM may rephrase),
                    i.e. the user was actually told the outcome
  turns             user turns per scenario; corrections should not add extra turns
  latency           per-stage p50/p95 from the trace, plus client round trip through the API

Known-defect scenarios (kind = known_defect) document bugs that are not fixed yet. They are
reported separately and excluded from the headline numbers, so a fix shows up as a change.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import replace
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from clinic_assistant.api.app import create_app  # noqa: E402
from clinic_assistant.api.settings import NLU_MODES, ApiSettings  # noqa: E402
from clinic_assistant.config import load_settings  # noqa: E402

TODAY = "2026-12-07"  # a Monday; scenario dates and expected slots assume this
SCENARIOS = ROOT / "data" / "dialogue_scenarios.jsonl"
RESULTS = ROOT / "results"
STAGES = ("nlu", "policy", "render", "total")


def load_scenarios(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile; enough for a few hundred samples."""
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, min(len(s) - 1, math.ceil(p / 100 * len(s)) - 1))
    return round(s[k], 2)


def check_turn(expect: dict, res: dict) -> dict:
    """Compare one API response with the turn's expectations."""
    trace = res["trace"]
    wanted = expect["action"] if isinstance(expect["action"], list) else [expect["action"]]
    out: dict[str, Any] = {"action_ok": trace["action"] in wanted, "slot_hits": 0, "slot_total": 0,
                           "reply_hits": 0, "reply_total": 0, "phase_ok": True, "problems": []}
    if not out["action_ok"]:
        out["problems"].append(f"action {trace['action']!r}, expected {'/'.join(wanted)}")
    for k, v in (expect.get("slots") or {}).items():
        out["slot_total"] += 1
        got = trace["slots"].get(k)
        if got == v:
            out["slot_hits"] += 1
        else:
            out["problems"].append(f"slot {k}={got!r}, expected {v!r}")
    for phrase in expect.get("reply_has") or []:
        out["reply_total"] += 1
        # "a|b" accepts either wording, since the LLM may rephrase the template.
        if any(alt.strip().lower() in res["reply"].lower() for alt in phrase.split("|")):
            out["reply_hits"] += 1
        else:
            out["problems"].append(f"reply lacks {phrase!r}")
    if "phase" in expect and trace["phase"] != expect["phase"]:
        out["phase_ok"] = False
        out["problems"].append(f"phase {trace['phase']!r}, expected {expect['phase']!r}")
    return out


def run_scenario(sc: dict, api: ApiSettings, settings, run: int) -> dict:
    client = TestClient(create_app(api, settings=settings))
    sid = f"eval-{sc['id']}-{run}"
    turns, latencies, round_trips = [], [], []
    for i, expect in enumerate(sc["turns"], 1):
        t0 = time.perf_counter()
        r = client.post("/api/chat", json={"session_id": sid, "message": expect["user"]})
        round_trips.append((time.perf_counter() - t0) * 1000)
        if r.status_code != 200:
            turns.append({"turn": i, "user": expect["user"], "reply": None, "action_ok": False,
                          "slot_hits": 0, "slot_total": len(expect.get("slots") or {}),
                          "reply_hits": 0, "reply_total": len(expect.get("reply_has") or []),
                          "phase_ok": False, "problems": [f"HTTP {r.status_code}"]})
            continue
        res = r.json()
        latencies.append(res["trace"]["latency_ms"])
        check = check_turn(expect, res)
        turns.append({"turn": i, "user": expect["user"], "reply": res["reply"],
                      "action": res["trace"]["action"], "used_llm_render": res["trace"]["used_llm_render"],
                      "grounded": res["trace"]["grounded"], **check})
    ok = all(t["action_ok"] and t["phase_ok"] and not t["problems"] for t in turns)
    return {"id": sc["id"], "kind": sc["kind"], "title": sc["title"], "run": run, "success": ok,
            "turns": turns, "latency_ms": latencies, "round_trip_ms": [round(x, 2) for x in round_trips]}


def summarise(runs: list[dict]) -> dict:
    turns = [t for r in runs for t in r["turns"]]
    lat = {s: [l[s] for r in runs for l in r["latency_ms"]] for s in STAGES}
    rt = [x for r in runs for x in r["round_trip_ms"]]
    ratio = lambda a, b: round(a / b, 3) if b else None  # noqa: E731
    return {
        "scenario_runs": len(runs),
        "task_success": ratio(sum(r["success"] for r in runs), len(runs)),
        "action_accuracy": ratio(sum(t["action_ok"] for t in turns), len(turns)),
        "slot_accuracy": ratio(sum(t["slot_hits"] for t in turns), sum(t["slot_total"] for t in turns)),
        "reply_checks": ratio(sum(t["reply_hits"] for t in turns), sum(t["reply_total"] for t in turns)),
        "turns_per_scenario": round(len(turns) / len(runs), 2) if runs else None,
        "llm_rendered_share": ratio(sum(bool(t.get("used_llm_render")) for t in turns), len(turns)),
        "grounded_share": ratio(sum(bool(t.get("grounded", True)) for t in turns), len(turns)),
        "latency_ms": {s: {"p50": percentile(v, 50), "p95": percentile(v, 95)} for s, v in lat.items()},
        "round_trip_ms": {"p50": percentile(rt, 50), "p95": percentile(rt, 95)},
    }


def environment(args, settings) -> dict:
    def ver(pkg: str) -> str | None:
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return None
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True, timeout=5).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        commit = None
    llm_on = settings.llm_available and args.mode != "rules"
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "git_commit": commit,
        "mode": args.mode,
        "today": TODAY,
        "repeats": args.repeats,
        "scenario_file_sha256": hashlib.sha256(SCENARIOS.read_bytes()).hexdigest()[:16],
        "llm": {"enabled": llm_on, "provider": settings.provider if llm_on else None,
                "nlu_model": settings.nlu_model if llm_on else None,
                "render_model": settings.render_model if llm_on else None,
                "temperature": settings.temperature if llm_on else None},
        "python": platform.python_version(),
        "platform": platform.platform(),
        "libraries": {p: ver(p) for p in ("fastapi", "starlette", "pydantic", "httpx", "openai")},
    }


def markdown(report: dict) -> str:
    env, main, known = report["environment"], report["summary"], report["known_defects"]
    pct = lambda v: "n/a" if v is None else f"{v * 100:.1f}%"  # noqa: E731
    lines = [
        "# Dialogue evaluation",
        "",
        f"Mode `{env['mode']}`, {env['repeats']} repeat(s), today fixed at {env['today']}, "
        f"commit `{env['git_commit']}`, run {env['timestamp']}.",
        f"LLM: {env['llm']['nlu_model'] or 'off'}. Python {env['python']}, FastAPI "
        f"{env['libraries']['fastapi']}, Pydantic {env['libraries']['pydantic']}.",
        "Command: `python scripts/eval_dialogue.py --mode " + env["mode"] +
        f" --repeats {env['repeats']}`",
        "",
        "## Headline (use cases and edge cases)",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Task success | {pct(main['task_success'])} of {main['scenario_runs']} scenario runs |",
        f"| Action accuracy | {pct(main['action_accuracy'])} |",
        f"| Slot accuracy | {pct(main['slot_accuracy'])} |",
        f"| Reply checks | {pct(main['reply_checks'])} |",
        f"| Turns per scenario | {main['turns_per_scenario']} |",
        f"| Replies phrased by the LLM | {pct(main['llm_rendered_share'])} |",
        f"| API round trip p50 / p95 | {main['round_trip_ms']['p50']} / {main['round_trip_ms']['p95']} ms |",
        "",
        "## Latency per stage (ms)",
        "",
        "| Stage | p50 | p95 |",
        "|---|---|---|",
    ]
    for s in STAGES:
        lines.append(f"| {s} | {main['latency_ms'][s]['p50']} | {main['latency_ms'][s]['p95']} |")
    lines += ["", "## Scenarios", "", "| ID | Kind | Scenario | Turns | Passed runs |", "|---|---|---|---|---|"]
    for sc in report["per_scenario"]:
        lines.append(f"| {sc['id']} | {sc['kind'].replace('_', ' ')} | {sc['title']} | {sc['turns']} | "
                     f"{sc['passed']}/{sc['runs']} |")
    failures = [f for f in report["failures"]]
    if failures:
        lines += ["", "## Failures", "", "| ID | Turn | User said | Problem |", "|---|---|---|---|"]
        for f in failures:
            lines.append(f"| {f['id']} | {f['turn']} | {f['user']} | {'; '.join(f['problems'])} |")
    if known["runs"]:
        lines += ["", f"Known defects passing: {known['passed']}/{known['runs']} runs "
                  "(excluded from the headline)."]
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate the assistant end to end through the API.")
    ap.add_argument("--mode", choices=NLU_MODES, default="rules")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--only", nargs="*", help="scenario ids to run, e.g. UC1 E3")
    ap.add_argument("--markdown", help="also write a Markdown summary to this path")
    ap.add_argument("--show-failures", action="store_true")
    args = ap.parse_args()
    if args.repeats < 1:
        ap.error("--repeats must be at least 1")

    # Fresh in-memory bookings: an evaluation must not read or write data/bookings.db.
    settings = replace(load_settings(), bookings_db_path=Path(":memory:"))
    api = ApiSettings(mode=args.mode, today=TODAY)
    scenarios = load_scenarios(SCENARIOS)
    if args.only:
        scenarios = [s for s in scenarios if s["id"] in set(args.only)]

    runs = [run_scenario(sc, api, settings, rep) for rep in range(1, args.repeats + 1) for sc in scenarios]
    main_runs = [r for r in runs if r["kind"] != "known_defect"]
    known_runs = [r for r in runs if r["kind"] == "known_defect"]

    per_scenario = [{"id": sc["id"], "kind": sc["kind"], "title": sc["title"], "turns": len(sc["turns"]),
                     "runs": sum(r["id"] == sc["id"] for r in runs),
                     "passed": sum(r["id"] == sc["id"] and r["success"] for r in runs)} for sc in scenarios]
    failures, seen = [], set()
    for r in runs:
        for t in r["turns"]:
            key = (r["id"], t["turn"], tuple(t["problems"]))
            if t["problems"] and key not in seen:
                seen.add(key)
                failures.append({"id": r["id"], "kind": r["kind"], "turn": t["turn"], "user": t["user"],
                                 "reply": t["reply"], "problems": t["problems"]})

    report = {
        "environment": environment(args, settings),
        "summary": summarise(main_runs),
        "known_defects": {"runs": len(known_runs), "passed": sum(r["success"] for r in known_runs)},
        "per_scenario": per_scenario,
        "failures": failures,
        "runs": runs,
    }

    RESULTS.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = RESULTS / f"dialogue_eval_{args.mode}_{stamp}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    text = markdown(report)
    print(text)
    if args.show_failures and failures:
        print("Failure replies:")
        for f in failures:
            print(f"  {f['id']} turn {f['turn']}: {f['user']!r} -> {f['reply']!r}")
    if args.markdown:
        Path(args.markdown).write_text(text, encoding="utf-8")
        print(f"Markdown summary written to {args.markdown}")
    print(f"Full results written to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
