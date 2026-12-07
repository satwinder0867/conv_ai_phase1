"""Evaluate the NLU on the labeled test set.

    python scripts/eval_nlu.py --modes rules            # offline, free
    python scripts/eval_nlu.py --modes rules hybrid llm # needs an LLM provider key in .env
    python scripts/eval_nlu.py --modes hybrid --repeats 3

Reproducibility: the reference date is fixed (TODAY), temperature comes from
.env (default 0), and the model IDs / library versions are written into the
results JSON next to the numbers.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from clinic_assistant.config import load_settings  # noqa: E402
from clinic_assistant.nlu.hybrid import NLUEngine  # noqa: E402
from clinic_assistant.schemas import ConversationContext, Slots  # noqa: E402

TODAY = "2026-12-07"
TESTSET = ROOT / "data" / "nlu_testset.jsonl"


def load_cases() -> list[dict]:
    with open(TESTSET, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def make_ctx(raw: dict | None) -> ConversationContext:
    raw = dict(raw or {})
    raw["today"] = TODAY
    if "current_slots" in raw:
        raw["current_slots"] = Slots(**raw["current_slots"])
    return ConversationContext(**raw)


def run_once(engine: NLUEngine, cases: list[dict]) -> dict:
    tp = fp = fn = 0
    intent_ok = exact = 0
    latencies: list[float] = []
    sources: dict[str, int] = {}
    llm_attempts = parse_errors = 0
    failures: list[dict] = []
    calls_before = len(engine.client.calls) if engine.client is not None else 0

    for case in cases:
        r = engine.parse(case["text"], make_ctx(case.get("context")))
        pred = r.slots.filled()
        exp = case["slots"]
        pairs_p, pairs_e = set(pred.items()), set(exp.items())
        tp += len(pairs_p & pairs_e)
        fp += len(pairs_p - pairs_e)
        fn += len(pairs_e - pairs_p)
        ok_intent = r.intent.value == case["intent"]
        intent_ok += ok_intent
        exact += ok_intent and pairs_p == pairs_e
        latencies.append(r.latency_ms)
        sources[r.source] = sources.get(r.source, 0) + 1
        if any(w.startswith("llm_failed") for w in r.warnings):
            llm_attempts += 1
            parse_errors += any("LLMParseError" in w for w in r.warnings)
        elif r.source in ("llm", "hybrid"):
            llm_attempts += 1
        if not (ok_intent and pairs_p == pairs_e):
            failures.append({"id": case["id"], "text": case["text"],
                             "expected": [case["intent"], exp],
                             "got": [r.intent.value, pred], "source": r.source})

    n = len(cases)
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    lat = sorted(latencies)
    api_calls = (len(engine.client.calls) - calls_before) if engine.client is not None else 0
    return {
        "n": n,
        "intent_accuracy": intent_ok / n,
        "slot_precision": prec, "slot_recall": rec, "slot_f1": f1,
        "exact_match": exact / n,
        "llm_call_rate": api_calls / n,
        "sources": sources,
        "llm_json_failure_rate": (parse_errors / llm_attempts) if llm_attempts else None,
        "latency_ms_mean": statistics.mean(latencies),
        "latency_ms_p95": lat[min(n - 1, int(0.95 * n))],
        "failures": failures,
    }


def env_info(settings) -> dict:
    sdk_name = "anthropic" if settings.protocol == "anthropic" else "openai"
    try:
        sdk = __import__(sdk_name).__version__
    except ImportError:
        sdk = None
    import pydantic
    return {
        "date": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(), "platform": platform.platform(),
        "provider": settings.provider, "base_url": settings.base_url,
        "sdk": f"{sdk_name}=={sdk}", "pydantic": pydantic.__version__,
        "nlu_model": settings.nlu_model, "render_model": settings.render_model,
        "temperature": settings.temperature, "max_retries": settings.max_retries,
        "rule_confidence_threshold": settings.rule_confidence_threshold,
        "reference_date": TODAY,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["rules"], choices=["rules", "hybrid", "llm"])
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--show-failures", action="store_true")
    args = ap.parse_args()

    settings = load_settings()
    cases = load_cases()
    report = {"environment": env_info(settings), "modes": {}}

    for mode in args.modes:
        engine = NLUEngine(settings=settings, mode=mode)
        if mode != "rules" and engine.client is None:
            print(f"[skip] mode={mode}: LLM not available "
                  f"(set LLM_PROVIDER + its API key in .env and LLM_ENABLED=true)")
            continue
        runs = [run_once(engine, cases) for _ in range(args.repeats)]
        report["modes"][mode] = runs

    print(f"\n| mode | intent acc | slot P | slot R | slot F1 | exact | LLM calls/turn | mean ms | p95 ms |")
    print("|---|---|---|---|---|---|---|---|---|")
    for mode, runs in report["modes"].items():
        avg = lambda k: statistics.mean(r[k] for r in runs)  # noqa: E731
        sd = statistics.pstdev(r["intent_accuracy"] for r in runs) if len(runs) > 1 else 0.0
        print(f"| {mode} | {avg('intent_accuracy'):.3f} (sd {sd:.3f}) | {avg('slot_precision'):.3f} | "
              f"{avg('slot_recall'):.3f} | {avg('slot_f1'):.3f} | {avg('exact_match'):.3f} | "
              f"{avg('llm_call_rate'):.2f} | {avg('latency_ms_mean'):.1f} | {avg('latency_ms_p95'):.1f} |")

    if args.show_failures:
        for mode, runs in report["modes"].items():
            print(f"\n--- {mode}: mismatches (run 1) ---")
            for f in runs[0]["failures"]:
                print(f"#{f['id']} {f['text']!r}\n   expected {f['expected']}\n   got      {f['got']} [{f['source']}]")

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    path = out / f"nlu_eval_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
