"""Interactive demo of Member 1's module - handy for the recorded video.

    python scripts/try_nlu.py                 # uses .env (hybrid if a key is set)
    python scripts/try_nlu.py --mode rules    # offline

Type a message; see the parsed intent/slots and how it was routed. Type
`/ctx hours` or `/ctx confirm` to simulate dialogue context, `/quit` to exit.
(The real conversation state belongs to Member 2; this just fakes a little.)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from clinic_assistant.llm.render import Responder  # noqa: E402
from clinic_assistant.nlu.hybrid import NLUEngine  # noqa: E402
from clinic_assistant.schemas import Action, ConversationContext, Intent, RenderRequest  # noqa: E402

PRESETS = {
    "none": ConversationContext(),
    "hours": ConversationContext(last_intent=Intent.ASK_HOURS),
    "confirm": ConversationContext(pending_action="awaiting_confirmation"),
    "booking": ConversationContext(last_intent=Intent.BOOK_APPOINTMENT,
                                   pending_action="awaiting_slot:date"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="hybrid", choices=["rules", "hybrid", "llm"])
    args = ap.parse_args()
    engine = NLUEngine(mode=args.mode)
    responder = Responder(engine.settings, client=engine.client)
    ctx = PRESETS["none"]
    print(f"mode={args.mode}  llm={'on' if engine.client else 'off'}  (/ctx none|hours|confirm|booking, /quit)")
    while True:
        try:
            text = input("\nyou> ")
        except (EOFError, KeyboardInterrupt):
            break
        if text.strip() == "/quit":
            break
        if text.startswith("/ctx "):
            ctx = PRESETS.get(text.split()[1], ctx)
            print(f"context -> {ctx.model_dump(exclude_none=True, exclude={'history'})}")
            continue
        r = engine.parse(text, ctx)
        print(r.model_dump_json(indent=2, exclude={"raw_text"}))
        # Show how the renderer would phrase a reply to the parsed intent.
        action = {
            Intent.EMERGENCY: Action.EMERGENCY_REDIRECT,
            Intent.OUT_OF_SCOPE: Action.OUT_OF_SCOPE,
            Intent.GREETING: Action.GREET,
            Intent.UNKNOWN: Action.CLARIFY,
        }.get(r.intent)
        if action:
            out = responder.render(RenderRequest(action=action, facts={"clinic_name": "CityCare Clinic"}))
            print(f"bot> {out.text}")


if __name__ == "__main__":
    main()
