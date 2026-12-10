# CityCare Clinic Appointment Assistant

A task-oriented conversational AI for a mock clinic. It answers questions about doctors,
services and opening hours, and books appointments over several turns: it remembers what the
user said earlier, asks for anything missing, accepts corrections, and checks availability
before confirming.

Built for BITS Pilani WILP, Conversational AI (S1-26_AIMLCZG521), Assignment 1, Phase I.
All data is synthetic.

## Contents
- [What it does](#what-it-does)
- [Example conversation](#example-conversation)
- [Architecture](#architecture)
- [Setup](#setup)
- [Run](#run)
- [Tests and evaluation](#tests-and-evaluation)
- [Project layout](#project-layout)
- [Configuration](#configuration)
- [Privacy](#privacy)
- [Contributions](#contributions)
- [Known limitations](#known-limitations)
- [Documentation](#documentation)

## What it does

| Use case | Example message | What the assistant does |
|---|---|---|
| Directory questions | "Who is the dermatologist?" | Lists matching doctors and their working days |
| Opening hours | "What are your hours on Saturday?" | States the hours, or that the clinic is closed |
| Booking over several turns | "Book a cardiologist" → "Wednesday" → "3pm" | Asks for each missing detail, then the patient's name and mobile number, and reads the booking back |
| Corrections | "Actually make it Friday" | Changes only the date, keeps everything else, and re-checks availability |
| Unavailable slots | "Book Dr Rao on Friday at 10am" | Offers up to three free alternatives; "the second one" picks one |
| Cancelling | "Cancel my appointment" | Reads the booking back with its reference and cancels only after a yes; asks which one if there are several |

It also:
- rejects past dates, unknown doctors, invalid names and invalid phone numbers without losing the rest of the message;
- checks the doctor's working day as soon as a date is given;
- understands "morning 10" as 10:00 AM, and answers "afternoon" with the free afternoon slots;
- reschedules an existing booking when the user corrects it after booking;
- stops a booking in progress on "never mind" or "stop", without booking anything;
- redirects emergencies ("I have chest pain") to the emergency number at once;
- declines medical advice and off-topic questions politely.

## Example conversation

Run offline with `python scripts/chat.py --mode rules --today 2026-12-07`:

```
you> book Dr Rao on Friday at 10am
bot> Sorry, Dr. Anita Rao on Friday, 11 December 2026 at 10:00 AM isn't available. I can offer:
     Dr. Anita Rao on Friday, 11 December 2026 at 9:30 AM; ... at 9:00 AM;
     Dr. Anita Rao on Monday, 14 December 2026 at 10:00 AM. Which would you prefer?
you> the first one
bot> Got it, Dr. Anita Rao on Friday, 11 December 2026 at 9:30 AM. May I have the patient's full name?
you> Priya Sharma
bot> ... What is the best contact number? (10-digit mobile)
you> 98765 43210
bot> Please confirm: Dr. Anita Rao on Friday, 11 December 2026 at 9:30 AM, for Priya Sharma
     (mobile ******3210). Shall I book it? (yes/no)
you> yes
bot> Your appointment is booked: ... Your booking reference is CC-1001.
you> actually make it 11am
bot> Updated. Now: Dr. Anita Rao on Friday, 11 December 2026 at 11:00 AM, for Priya Sharma
     (mobile ******3210). Is that right?
you> yes
bot> Your appointment is booked: ... Your booking reference is CC-1002.
you> cancel my appointment
bot> Cancel your appointment: Dr. Anita Rao on Friday, 11 December 2026 at 11:00 AM (ref CC-1002)? (yes/no)
you> yes
bot> Your appointment is cancelled: Dr. Anita Rao on Friday, 11 December 2026 at 11:00 AM (ref CC-1002).
```

## Architecture

```
 user text
    │
    ▼
 NLU (nlu/)            rules first; LLM only for unclear messages; every parse validated
    │  ParseResult: intent + this turn's slots + warnings
    ▼
 Dialogue manager      merges slots into the session state, applies corrections, validates,
 (dialogue/)           decides the next action ──► backend: hours, directory, availability, booking
    │  Decision: action + facts                       │
    │                                                 └── session store: memory or SQLite
    ▼
 Renderer (llm/)       LLM rewords using only the facts; grounding check; template fallback
    │
    ▼
 reply text
```

| Stage | How it works | Why |
|---|---|---|
| NLU | Regex and dictionary rules with confidence scores; the LLM is called only when rules are unsure; LLM output is validated against the clinic directory | Fast, free and testable for clear messages; still handles vague ones |
| Dialogue manager | Deterministic Python state machine with five phases | Every decision is explainable and unit-tested; no model can skip a step |
| Backend | `ClinicDB` implements the `ClinicBackend` interface: directory from `data/clinic_directory.json`, 30-minute slots, bookings in SQLite (`data/bookings.db`) | Bookings survive restarts; a unique index makes double booking impossible; inputs are re-validated |
| Renderer | LLM rephrasing checked for invented dates, times, doctors and references | Natural replies that cannot state anything the backend didn't supply |
| Memory | Session state as JSON in memory or SQLite | Conversations survive a restart; each session is isolated |

Module contracts are in [docs/interfaces.md](docs/interfaces.md).

## Setup

Python 3.10 or newer.

**macOS / Linux / Prayogshala**
```bash
python -m venv .venv
```
```bash
source .venv/bin/activate
```
```bash
pip install -r requirements.txt
```
```bash
cp .env.example .env
```

**Windows (PowerShell)**
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Then open `.env` and set `LLM_PROVIDER` and that provider's API key. Never commit `.env`.
With no key, or with `LLM_ENABLED=false`, everything still runs in rules-only mode.

`.env` is hidden in most file browsers because its name starts with a dot: use `ls -a` to see it.

**On BITS Prayogshala** (JupyterLab in a GPU container), open **Launcher → Terminal** and run:
```bash
git clone https://github.com/satwinder0867/conv_ai_phase1.git && cd conv_ai_phase1
```
Then follow the macOS / Linux steps above. The container is deleted when the lab is stopped,
so recreate `.env` each session and download screenshots before stopping.

## Run

Full assistant in the terminal:
```bash
python scripts/chat.py --debug
```
Fully offline and reproducible (rules NLU, template replies, fixed date):
```bash
python scripts/chat.py --mode rules --today 2026-12-07 --debug
```
Keep conversations in SQLite:
```bash
python scripts/chat.py --db data/sessions.db
```

Commands inside the chat: `/state` shows what the assistant remembers (phone masked), `/reset`
starts over, `/quit` exits. `--debug` prints the intent, action, phase, slots, decision notes
and latency of each turn.

Web UI and API (open http://127.0.0.1:8000 after starting):
```bash
python scripts/serve.py --mode rules --today 2026-12-07 --bookings-db :memory:
```
`--bookings-db :memory:` starts every run with an empty calendar, so demo references and free
slots are the same each time. Drop it to keep bookings in `data/bookings.db`; use `--mode hybrid`
(the default) to use the LLM. The page has quick-start buttons for each use case, and shows the
pipeline trace (intent, action, slots, latency) of any reply you click; **Show memory**,
**Download transcript** (phone numbers masked) and **New conversation** are at the bottom.
API documentation is at http://127.0.0.1:8000/docs.

**Web UI on Prayogshala:** start the server as above, then open the lab's URL with `/lab`
replaced by `/proxy/8000/` (keep the trailing slash). The page uses relative URLs, so it works
under that prefix; `/docs` there also needs `--root-path` set to the full prefix before `/`.

NLU only (see how a single sentence is parsed):
```bash
python scripts/try_nlu.py
```

## Tests and evaluation

Run all tests (no network needed, about half a second):
```bash
python -m pytest -q
```

| Test file | Covers |
|---|---|
| `tests/test_dialogue.py` | The five use cases end to end, corrections, rescheduling, cancelling, alternatives, patient details, emergencies, invalid input, crashes, SQLite memory |
| `tests/test_rules_and_validate.py`, `tests/test_preprocess_dates.py` | Rule-based intent and slot extraction, date and time parsing, validation |
| `tests/test_hybrid_and_render.py` | Rules/LLM routing, LLM failure fallback, grounded rendering |
| `tests/test_client_and_config.py` | LLM client and settings |
| `tests/test_backend.py` | Directory, availability, SQLite bookings, validation, retrieval |
| `tests/test_api.py` | API endpoints, invalid requests, session isolation and reset, phone masking, error handling |
| `tests/test_eval_dialogue.py` | Scenario file format; every use-case and edge scenario passes offline |

NLU accuracy on the labelled test set, comparing modes (writes `results/*.json` with model IDs and library versions):
```bash
python scripts/eval_nlu.py --modes rules hybrid llm --repeats 3 --show-failures
```

End-to-end dialogue evaluation through the API: 6 use-case and 8 edge-case conversations, scored
on task success, action, slot and reply accuracy, turns and p50/p95 latency. Known defects are
reported separately. Results: [docs/evaluation.md](docs/evaluation.md).
```bash
python scripts/eval_dialogue.py --mode rules --repeats 3 --show-failures --markdown docs/evaluation.md
```

## Project layout

```
clinic_assistant/
  config.py            settings from environment variables
  schemas.py           shared data contracts between modules
  nlu/                 preprocess, dates, entities, rules, validate, llm_parser, hybrid
  llm/                 client, prompts, templates, grounding, render
  dialogue/            state, policy, manager, memory, backend interface, backend stub (tests)
  backend/             directory, availability + booking service, SQLite store, validation, retrieval
  api/                 FastAPI app, request/response models, API settings
web/                   chat page: index.html, style.css, app.js
data/
  clinic_directory.json   synthetic doctors, specialties, services, hours, FAQ, seeded busy slots
  nlu_testset.jsonl       50 labelled utterances
  dialogue_scenarios.jsonl  whole conversations for the dialogue evaluation
scripts/
  chat.py              full assistant in the terminal
  try_nlu.py           NLU demo
  eval_nlu.py          NLU evaluation
  serve.py             web UI and API server
  eval_dialogue.py     end-to-end dialogue evaluation
tests/                 pytest suite
docs/                  module guides, interfaces, contributions, screenshots
```

## Configuration

All settings come from `.env` (see `.env.example`):

| Variable | Purpose | Default |
|---|---|---|
| `LLM_PROVIDER` | `gemini`, `groq`, `openrouter` or `anthropic` | `gemini` |
| `GEMINI_API_KEY` (or the chosen provider's key) | API key | none |
| `LLM_ENABLED` | `false` turns off every LLM call | `true` |
| `NLU_MODEL`, `RENDER_MODEL` | Exact model IDs (record them in the report) | provider default |
| `LLM_TEMPERATURE` | Sampling temperature | `0` |
| `RULE_CONFIDENCE_THRESHOLD` | Rules answer alone above this confidence | `0.85` |
| `DIRECTORY_PATH` | Clinic directory file | `data/clinic_directory.json` |
| `EMERGENCY_NUMBER` | Number given in emergency replies | `112` |
| `BOOKINGS_DB_PATH` | SQLite file for bookings | `data/bookings.db` |

`scripts/serve.py` flags override the API settings `API_MODE`, `API_TODAY`, `API_DB_PATH`,
`API_MAX_MESSAGE_CHARS` and `API_ROOT_PATH`.

## Privacy

- All doctors, schedules and test patients are synthetic. Use made-up names and numbers in transcripts, screenshots and the video.
- The patient's phone number is masked (`******3210`) in every reply, trace, debug view and LLM prompt. The full number exists only in the session state and the booking record.
- API keys live only in `.env`, which is git-ignored.

## Contributions

| Member | Module | Details |
|---|---|---|
| **Satwinder Singh** | NLP and LLM integration: rule-based and hybrid NLU, LLM client, grounded reply generation, NLU evaluation | [Contributions](docs/contributions.md#satwinder-singh-nlp-and-llm-integration) · [Module guide](docs/satwinder_module_guide.md) |
| **Sumanth T P** | Dialogue management: state and memory, slot filling, corrections and rescheduling, cancelling, availability handling, patient details, chat CLI | [Contributions](docs/contributions.md#sumanth-t-p-dialogue-management) · [Module guide](docs/sumanth_module_guide.md) |
| **Ravi Kumar** | Backend: clinic data, availability, SQLite bookings, input validation, retrieval | [Contributions](docs/contributions.md#ravi-kumar-backend) · [Module guide](docs/ravi_module_guide.md) |
| **Vivek Agarwal** | API, web UI and end-to-end evaluation | [Contributions](docs/contributions.md#vivek-agarwal-api-web-ui-and-evaluation) · [Module guide](docs/vivek_module_guide.md) |

Commit-by-commit details are in [docs/contributions.md](docs/contributions.md).

## Known limitations

- Availability is synthetic (fixed 30-minute slots, one clinic, seeded busy slots); there is no real calendar or authentication.
- Only bookings made in the current conversation can be cancelled; there is no lookup by phone number yet.
- Vague answers like "the later one" need the LLM; in rules-only mode the assistant asks the user to rephrase.
- Only Indian mobile numbers are accepted, and patient names are not checked against any record.
- The web UI has no login; the server listens on `127.0.0.1` only unless `--host` says otherwise.
- LLM-only mode (`--mode llm`) takes seconds per turn and depends on the provider's free-tier quota; hybrid is the recommended mode. In both, slots the LLM returns are kept only when the user's message supports them.

## Documentation

| Document | Contents |
|---|---|
| [docs/interfaces.md](docs/interfaces.md) | Contracts between the NLU, dialogue manager, renderer, backend and UI |
| [docs/satwinder_module_guide.md](docs/satwinder_module_guide.md) | NLU and LLM integration, file by file |
| [docs/sumanth_module_guide.md](docs/sumanth_module_guide.md) | Dialogue management, file by file |
| [docs/ravi_module_guide.md](docs/ravi_module_guide.md) | Backend: directory, availability, SQLite bookings, validation, retrieval, file by file |
| [docs/vivek_module_guide.md](docs/vivek_module_guide.md) | API, web UI and evaluation, file by file |
| [docs/evaluation.md](docs/evaluation.md) | End-to-end dialogue evaluation results |
| [docs/contributions.md](docs/contributions.md) | Who built what, with commits |
| [docs/merge_notes_vivek_task.md](docs/merge_notes_vivek_task.md) | What failed when the API branch was merged, and what was fixed |
| [docs/screenshots/](docs/screenshots/) | Prayogshala runs |
