"""Start the assistant's HTTP API (and, from step 9, the web UI).

    python scripts/serve.py                                   # hybrid NLU, LLM if a key is set
    python scripts/serve.py --mode rules --today 2026-12-07   # fully offline, reproducible
    python scripts/serve.py --db data/sessions.db             # keep conversations in SQLite
    python scripts/serve.py --root-path /proxy/8000           # behind the Prayogshala proxy
    python scripts/serve.py --bookings-db :memory:            # empty calendar on every start (demos)

Then open http://127.0.0.1:8000/docs for the interactive API page.
"""
from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import uvicorn

from clinic_assistant.api.app import create_app
from clinic_assistant.api.settings import NLU_MODES, ApiSettings
from clinic_assistant.config import load_settings


def main() -> None:
    """Parse arguments, build the app and run it with uvicorn."""
    ap = argparse.ArgumentParser(description="Serve the CityCare clinic assistant API.")
    ap.add_argument("--mode", choices=NLU_MODES, default="hybrid",
                    help="NLU mode; 'rules' runs fully offline")
    ap.add_argument("--today", help="ISO date to use as today, e.g. 2026-12-07")
    ap.add_argument("--db", help="SQLite file for conversation memory (default: in memory)")
    ap.add_argument("--bookings-db", help="SQLite file for bookings, or :memory: for a fresh calendar "
                                          "(default: BOOKINGS_DB_PATH, i.e. data/bookings.db)")
    ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to accept outside connections")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--root-path", default="", help="URL prefix when behind a proxy, e.g. /proxy/8000")
    ap.add_argument("--max-message-chars", type=int, default=1000)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        api = ApiSettings(mode=args.mode, today=args.today, db_path=args.db,
                          max_message_chars=args.max_message_chars,
                          root_path=args.root_path.rstrip("/"))
    except ValueError as e:
        ap.error(str(e))

    settings = load_settings()
    if args.bookings_db:
        settings = replace(settings, bookings_db_path=Path(args.bookings_db))
    app = create_app(api, settings=settings)
    print(f"CityCare API  (NLU mode: {api.mode}, today: {api.today or 'real date'}, "
          f"sessions: {api.db_path or 'memory'}, bookings: {settings.bookings_db_path})", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
