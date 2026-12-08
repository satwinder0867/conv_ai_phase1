# Clinic Appointment Information Assistant (Conversational AI, Assignment 1)

Task-oriented assistant for a mock clinic: answers directory/hours questions and books
simulated appointments. **This repo currently contains Member 1's module** (NLP + LLM
integration) and **Member 2's module** (dialogue management: state, memory, slot filling,
corrections), with a stub backend until Member 3's lands. Modules plug in through `docs/interfaces.md`.

## Setup (Windows PowerShell shown; Linux/Prayogshala: `source .venv/bin/activate`)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env      # then set LLM_PROVIDER and its API key in .env (never commit it)
```
Python 3.10+ (developed on 3.15). With no key, or `LLM_ENABLED=false`, everything still runs in rules-only mode.

## Run
```
python scripts/chat.py --debug           # full multi-turn assistant (NLU + dialogue + replies)
python scripts/chat.py --mode rules --today 2026-12-07   # offline, reproducible demo
python scripts/try_nlu.py                # interactive: parse a sentence, see intent/slots/routing
python scripts/try_nlu.py --mode rules   # offline
pytest -q                                # 140+ tests, no network needed
python scripts/eval_nlu.py --modes rules hybrid llm --repeats 3 --show-failures
```

## Layout
```
clinic_assistant/
  config.py          env-driven settings
  schemas.py         shared data contracts (the interface)
  nlu/               preprocess, dates, entities, rules, validate, llm_parser, hybrid
  llm/               client, prompts, templates, grounding, render
  dialogue/          state, policy, manager, memory (in-memory/SQLite), backend interface + stub
data/                clinic_directory.json (Member 3), nlu_testset.jsonl (50 labeled utterances)
scripts/             chat.py (full assistant), try_nlu.py (NLU demo), eval_nlu.py (metrics)
tests/               pytest suite (uses a fake LLM client)
docs/                interfaces.md, member1_module_guide.md, member2_module_guide.md
```

## Reproducibility
Model IDs, temperature, thresholds come from `.env`; the evaluation script writes them, the
library versions and the reference date into `results/*.json` beside the metrics.

See `docs/member1_module_guide.md` and `docs/member2_module_guide.md` for file-by-file walkthroughs.
