"""Talk to the full assistant in the terminal (NLU -> dialogue manager -> renderer).

    python scripts/chat.py                       # hybrid NLU (uses the LLM if .env has a key)
    python scripts/chat.py --mode rules          # fully offline
    python scripts/chat.py --debug               # show intent, action, state after each turn
    python scripts/chat.py --db sessions.db      # persist the conversation in SQLite
    python scripts/chat.py --today 2026-12-07    # fix "today" for a reproducible demo

Commands while chatting: /state (show dialogue state), /reset, /quit
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from clinic_assistant.config import load_settings  # noqa: E402
from clinic_assistant.dialogue import DialogueManager  # noqa: E402
from clinic_assistant.dialogue.memory import InMemoryStore, SQLiteStore  # noqa: E402
from clinic_assistant.nlu.hybrid import NLUEngine  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--mode", choices=["hybrid", "rules", "llm"], default="hybrid")
    ap.add_argument("--session", default="cli")
    ap.add_argument("--db", help="SQLite file for conversation memory (default: in memory)")
    ap.add_argument("--today", help="ISO date to use as today")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    settings = load_settings()
    nlu = NLUEngine(settings, client=None, mode="rules") if args.mode == "rules" \
        else NLUEngine(settings, mode=args.mode)
    store = SQLiteStore(args.db) if args.db else InMemoryStore()
    dm = DialogueManager(nlu=nlu, settings=settings, store=store, today=args.today)

    llm = "on" if settings.llm_available and args.mode != "rules" else "off"
    print(f"CityCare assistant  (NLU mode: {args.mode}, LLM: {llm}, session: {args.session})")
    print("Type /state, /reset or /quit.\n")
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text == "/quit":
            break
        if text == "/reset":
            dm.reset(args.session)
            print("(conversation reset)\n")
            continue
        if text == "/state":
            st = dm.get_state(args.session)
            print(json.dumps(st.model_dump(exclude={"history"}), indent=2, default=str), "\n")
            continue

        r = dm.handle(text, session_id=args.session)
        print(f"bot> {r.reply}")
        if args.debug:
            filled = {k: v for k, v in r.slots.items() if v}
            print(f"     intent={r.intent.value} ({r.confidence}, {r.nlu_source})  "
                  f"action={r.action.value}  phase={r.phase}  pending={r.pending_action}")
            print(f"     slots={filled}  notes={r.notes}  warnings={r.nlu_warnings}  "
                  f"total={r.latency_ms['total']}ms")
        print()


if __name__ == "__main__":
    main()
