# Contributions

What each team member built, where it lives, and the commits that show it. Commit links point
to the GitHub repository; the module guides explain each file in detail.

| Member | Module | Code | Guide | Tests |
|---|---|---|---|---|
| Satwinder Singh | NLP and LLM integration | `clinic_assistant/nlu/`, `clinic_assistant/llm/`, `schemas.py`, `config.py` | [satwinder_module_guide.md](satwinder_module_guide.md) | 4 test files |
| Sumanth T P | Dialogue management | `clinic_assistant/dialogue/`, `scripts/chat.py` | [sumanth_module_guide.md](sumanth_module_guide.md) | `tests/test_dialogue.py`, 61 tests |
| Member 3 | Backend | not yet in the repository (a stub stands in) | — | — |
| Member 4 | UI, API integration, evaluation | not yet in the repository | — | — |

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

The full history is in `git log --author="Sumanth T P"` and `git log --author="Satwinder Singh"`.
