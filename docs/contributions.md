# Contributions

What each team member built, where it lives, and the commits that show it. Commit links point
to the GitHub repository; the module guides explain each file in detail.

| Member | Module | Code | Guide | Tests |
|---|---|---|---|---|
| Satwinder Singh | NLP and LLM integration | `clinic_assistant/nlu/`, `clinic_assistant/llm/`, `schemas.py`, `config.py` | [satwinder_module_guide.md](satwinder_module_guide.md) | 4 test files |
| Sumanth T P | Dialogue management | `clinic_assistant/dialogue/`, `scripts/chat.py` | [sumanth_module_guide.md](sumanth_module_guide.md) | `tests/test_dialogue.py`, 71 tests |
| Ravi Kumar | Backend | `clinic_assistant/backend/`, `data/clinic_directory.json` | [ravi_module_guide.md](ravi_module_guide.md) | `tests/test_backend.py`, 23 tests |
| Vivek Agarwal | API, web UI, evaluation | `clinic_assistant/api/`, `web/`, `scripts/serve.py`, `scripts/eval_dialogue.py`, `data/dialogue_scenarios.jsonl` | [vivek_module_guide.md](vivek_module_guide.md) | `tests/test_api.py`, `tests/test_eval_dialogue.py`, 45 tests |

---

## Satwinder Singh: NLP and LLM integration

Understands the user's message and phrases the assistant's reply.

**What was added**
- **Project setup:** dependencies, `.env.example`, environment-driven settings for four LLM providers (Gemini, Groq, OpenRouter, Anthropic).
- **Shared contracts** (`schemas.py`): `Intent`, `Slots`, `ParseResult`, `ConversationContext`, `Action`, `RenderRequest`, `RenderResult`, plus the interface document.
- **Rule-based NLU:** text normalisation, date and time parsing ("next Friday", "2pm"), entity lookup from the clinic directory, intent rules with confidence scores, and validation of every parse.
- **Hybrid NLU router:** rules answer clear messages; unclear ones go to the LLM; if the LLM is unavailable, the rules answer is used and flagged.
- **Grounded replies:** the LLM rewords replies using only the given facts; a grounding check rejects invented dates, times, doctors or references and falls back to fixed templates.
- **Evaluation:** a 50-utterance labelled test set and `scripts/eval_nlu.py` comparing rules, hybrid and LLM modes.
- **Evidence:** Prayogshala screenshots of the tests and a live LLM call (`docs/screenshots/`).

**Commits**
| Commit | Change |
|---|---|
| [9d57bde](https://github.com/satwinder0867/conv_ai_phase1/commit/9d57bde) | Project setup, dependencies and env template |
| [10bdeb3](https://github.com/satwinder0867/conv_ai_phase1/commit/10bdeb3) | Shared schemas, settings and interface contract |
| [5f5cb52](https://github.com/satwinder0867/conv_ai_phase1/commit/5f5cb52) | Rule-based NLU: preprocessing, dates, entities, rules, validation |
| [c29b7d1](https://github.com/satwinder0867/conv_ai_phase1/commit/c29b7d1) | Provider-neutral LLM client and hybrid NLU router |
| [46eb347](https://github.com/satwinder0867/conv_ai_phase1/commit/46eb347) | Grounded response generation with template fallback |
| [6d7d323](https://github.com/satwinder0867/conv_ai_phase1/commit/6d7d323) | Tests, labelled test set, evaluation scripts and module guide |
| [4d32c48](https://github.com/satwinder0867/conv_ai_phase1/commit/4d32c48) | Prayogshala run screenshots |

---

## Sumanth T P: Dialogue management

Remembers the conversation, decides the next step, and drives the booking to completion.

**What was added**
- **Dialogue state and memory:** the booking in progress, the conversation phase (collecting, awaiting confirmation, choosing an alternative, booked), the last 20 turns and past bookings; kept in memory or in SQLite so a conversation survives a restart.
- **Slot filling:** asks for the doctor or specialty, date and time in order, keeping earlier answers across turns.
- **Corrections and rescheduling:** "actually make it Friday" changes only the date; a correction after booking moves the booking and cancels the old one.
- **Input guardrails:** past dates, unknown doctors and invalid values are rejected without losing the rest of the message.
- **Availability handling:** checks the doctor's working day as soon as the date is known, offers up to three alternatives when a slot is taken, lets the user pick one ("the second one"), and re-checks if the slot is taken at the moment of booking.
- **Natural time answers:** "morning 10" becomes 10:00 AM; "afternoon" lists the free afternoon slots.
- **Fixes from the end-to-end evaluation:** "yesterday" and "last Friday" are now rejected as past dates, and a patient name like "Priya Sharma" typed while alternatives are offered no longer switches the doctor to Dr. Priya Nair. Both are now edge-case scenarios E7 and E8. The surname clash K3 ("Rahul Verma" against Dr. Rohan Verma) is fixed too and is now E9.
- **LLM-mode fixes:** slots the LLM returns are kept only when the message supports them (no invented doctor, service, date or time), a specialty placed in the doctor field is moved, slots attached to greetings, yes/no answers or off-topic messages are dropped, a weekday is kept only for hours questions, "next week" alone no longer becomes an exact date, an LLM rewording must ask for the detail the template asks for, an ordinal picks an alternative whatever the intent label, times like "2.30pm" are read, and a booking right after a one-doctor directory answer uses that doctor.
- **Cancelling:** "cancel my appointment" reads the booking back and cancels only after a yes; with several bookings it asks which, and a reference, date or doctor narrows the choice. "Never mind" or "stop" during a booking abandons it, and abandoning a reschedule keeps the original booking.
- **Patient details:** asks for the patient's name and a 10-digit mobile number only after the slot is confirmed free, validates both, keeps them for later bookings, and masks the number (`******3210`) everywhere it is shown.
- **Safety and robustness:** an emergency ends any booking in progress; a crash in any stage still returns a polite reply without corrupting the saved state.
- **Backend interface and stub:** the contract the real backend must implement, with a working stub so the full conversation runs today.
- **Chat CLI:** `scripts/chat.py`, with a fully offline mode and a debug view showing intent, action, state and latency for each turn.
- **Shared contract additions:** eight reply actions (`ask_what_to_change`, `suggest_times` and six for cancelling) and patient prompts in the reply templates.

**Commits**
| Commit | Change |
|---|---|
| [ea64af8](https://github.com/satwinder0867/conv_ai_phase1/commit/ea64af8) | `ask_what_to_change` action in the shared contract |
| [4a0a591](https://github.com/satwinder0867/conv_ai_phase1/commit/4a0a591) | Dialogue state model and session memory stores |
| [ae68e82](https://github.com/satwinder0867/conv_ai_phase1/commit/ae68e82) | Backend interface and stub directory backend |
| [355823b](https://github.com/satwinder0867/conv_ai_phase1/commit/355823b) | Dialogue policy and manager |
| [a808f69](https://github.com/satwinder0867/conv_ai_phase1/commit/a808f69) | Interactive chat CLI |
| [b365804](https://github.com/satwinder0867/conv_ai_phase1/commit/b365804) | Dialogue tests for the use cases and edge cases |
| [787ee21](https://github.com/satwinder0867/conv_ai_phase1/commit/787ee21) | `suggest_times` action in the shared contract |
| [b6b053f](https://github.com/satwinder0867/conv_ai_phase1/commit/b6b053f) | Working-day check and time-of-day answers |
| [927a803](https://github.com/satwinder0867/conv_ai_phase1/commit/927a803) | Fully offline rules mode in the chat CLI |
| [548f99b](https://github.com/satwinder0867/conv_ai_phase1/commit/548f99b) | Tests for the working-day check and time-of-day answers |
| [02d9b3a](https://github.com/satwinder0867/conv_ai_phase1/commit/02d9b3a) | Docstrings and comments for the dialogue modules |
| [990618a](https://github.com/satwinder0867/conv_ai_phase1/commit/990618a) | Patient name and phone prompts and read-back in reply templates |
| [81640ad](https://github.com/satwinder0867/conv_ai_phase1/commit/81640ad) | Patient name and phone in dialogue state and bookings |
| [9252f0a](https://github.com/satwinder0867/conv_ai_phase1/commit/9252f0a) | Collect and validate patient name and phone |
| [de3da27](https://github.com/satwinder0867/conv_ai_phase1/commit/de3da27) | Phone masking in the chat CLI state view |
| [dc7fb9d](https://github.com/satwinder0867/conv_ai_phase1/commit/dc7fb9d) | Tests for patient detail collection, validation and masking |
| [1602803](https://github.com/satwinder0867/conv_ai_phase1/commit/1602803) | Cancellation actions with reply templates and LLM guidance |
| [6188a9d](https://github.com/satwinder0867/conv_ai_phase1/commit/6188a9d) | Cancellation phases and booking status in dialogue state |
| [9d456f5](https://github.com/satwinder0867/conv_ai_phase1/commit/9d456f5) | Cancel booking flow with confirmation and stop-booking handling |
| [6255b12](https://github.com/satwinder0867/conv_ai_phase1/commit/6255b12) | Tests for cancelling bookings and abandoning a booking in progress |
| [9d02749](https://github.com/satwinder0867/conv_ai_phase1/commit/9d02749) | Past relative dates ("yesterday", "last Friday") resolved so they are rejected |
| [919f420](https://github.com/satwinder0867/conv_ai_phase1/commit/919f420) | A patient's full name no longer changes the doctor |
| [4c3c6ff](https://github.com/satwinder0867/conv_ai_phase1/commit/4c3c6ff) | Fixed known defects become edge-case scenarios E7 and E8 |

---

## Ravi Kumar: Backend

Holds the clinic's data, decides whether a slot can be booked, and records bookings.

**What was added**
- **Clinic data:** extended `data/clinic_directory.json` to 9 doctors and 7 services, with a FAQ and seeded busy slots for demos; the keys the NLU reads were kept.
- **Directory lookup:** doctors by name or specialty, services, opening hours per weekday, specialty of a doctor.
- **Availability:** 30-minute slots within opening hours on each doctor's working days; reasons `clinic_closed`, `outside_hours`, `doctor_not_working`, `already_booked`, `no_doctor_for_specialty`; up to three nearest alternatives.
- **Booking store:** bookings in SQLite (`data/bookings.db`) with references `CC-1001…`; a unique index makes double booking impossible; cancelling frees the slot; bookings survive a restart.
- **Input safety:** the backend re-validates doctor, date (including past dates), time, phone and booking reference; parameterised SQL only; phone numbers never logged.
- **Retrieval:** keyword search over the directory and FAQ, each result citing its source.
- **Wiring:** `ClinicDB` is the default backend of the dialogue manager; `BOOKINGS_DB_PATH` setting.
- **Tests:** `tests/test_backend.py`, 23 tests, including an end-to-end booking through the dialogue manager.

**Commits**
| Commit | Change |
|---|---|
| [00034d6](https://github.com/satwinder0867/conv_ai_phase1/commit/00034d6) | Backend package: directory, availability, SQLite store, validation, retrieval |
| [a922783](https://github.com/satwinder0867/conv_ai_phase1/commit/a922783) | Extended clinic directory data |
| [95ca024](https://github.com/satwinder0867/conv_ai_phase1/commit/95ca024) | Backend wired as the dialogue manager default, `BOOKINGS_DB_PATH` setting |
| [72afe15](https://github.com/satwinder0867/conv_ai_phase1/commit/72afe15) | Backend tests and module guide |

---

## Vivek Agarwal: API, web UI and evaluation

Puts the assistant behind an HTTP API, gives it a browser front end, and measures it end to end.

**What was added**
- **API** (`clinic_assistant/api/`): FastAPI app with `/api/chat`, session reset and state, health and directory endpoints; request validation (session id pattern, blank and oversized messages); every error returned as JSON; works behind the Prayogshala proxy.
- **Web UI** (`web/`): chat page with quick-start buttons for each use case, a pipeline trace panel (intent, confidence, action, phase, slots, notes, per-stage latency), memory view, transcript download with phone numbers masked, and a new-conversation button.
- **Serve script** (`scripts/serve.py`): mode, fixed date, session and bookings database, host, port and proxy prefix flags.
- **Evaluation** (`scripts/eval_dialogue.py`, `data/dialogue_scenarios.jsonl`): 6 use-case and 8 edge-case conversations, plus known defects tracked separately; task success, action, slot and reply accuracy, turns and p50/p95 latency; environment record in every result. Results in [evaluation.md](evaluation.md).
- **Defects found and reported:** past dates via "yesterday" and a patient name changing the doctor (now fixed by Sumanth, E7 and E8), and the surname clash K3 (also fixed, now E9).
- **Tests:** `tests/test_api.py` (28) and `tests/test_eval_dialogue.py` (17).

**Commits**
| Commit | Change |
|---|---|
| [1cd0a88](https://github.com/satwinder0867/conv_ai_phase1/commit/1cd0a88) | FastAPI, uvicorn and httpx added to requirements |
| [c927a6b](https://github.com/satwinder0867/conv_ai_phase1/commit/c927a6b) | API settings: NLU mode, fixed date, message limit, proxy root path |
| [d3b616f](https://github.com/satwinder0867/conv_ai_phase1/commit/d3b616f) | Request and response models for the chat API |
| [99b341e](https://github.com/satwinder0867/conv_ai_phase1/commit/99b341e) | FastAPI app with chat, session, state, health and directory endpoints |
| [2814f65](https://github.com/satwinder0867/conv_ai_phase1/commit/2814f65) | Serve script to run the API locally or behind a proxy |
| [e4970e5](https://github.com/satwinder0867/conv_ai_phase1/commit/e4970e5) | Web chat UI with pipeline trace, memory view and transcript download |
| [f7862d9](https://github.com/satwinder0867/conv_ai_phase1/commit/f7862d9) | API tests, including invalid input and session handling |
| [d92820e](https://github.com/satwinder0867/conv_ai_phase1/commit/d92820e) | End-to-end dialogue evaluation with scenario set |
| [7066a0c](https://github.com/satwinder0867/conv_ai_phase1/commit/7066a0c) | `--bookings-db` flag for repeatable demos; surname clash tracked as K3 |

The full history is in `git log --author="Sumanth T P"`, `git log --author="Satwinder Singh"`, `git log --author="Ravi Kumar"` and `git log --author="Vivek Agarwal"`.
