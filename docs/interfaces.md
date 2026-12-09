# Interface contract (Member 1 ⇄ Members 2, 3, 4)

Source of truth: `clinic_assistant/schemas.py`. Change it only after telling the others.

## 1. Parsing — Member 2 calls this

```python
from clinic_assistant.nlu.hybrid import NLUEngine
from clinic_assistant.schemas import ConversationContext

nlu = NLUEngine()                       # build once at app start
result = nlu.parse(user_text, context)  # -> ParseResult   (never raises)
```

### `ConversationContext` (Member 2 fills this in before every call)
| field | meaning |
|---|---|
| `history` | last turns `[Turn(role, text)]` (NLU uses the last 6) |
| `current_slots` | slots the dialogue manager already holds (booking in progress) |
| `last_intent` | intent of the previous user turn |
| `pending_action` | `"awaiting_confirmation"`, `"awaiting_slot:<name>"`, or `None` |
| `today` | ISO date override (tests). `None` = real today |

### `ParseResult` (what Member 2 receives)
| field | meaning |
|---|---|
| `intent` | `greeting, ask_directory, ask_hours, book_appointment, modify_booking, confirm, deny, out_of_scope, emergency, unknown` |
| `slots` | **delta only** — values found in *this* utterance. Member 2 merges them into state |
| `confidence` | 0–1 |
| `needs_clarification` / `clarification_reason` | NLU cannot give a safe parse; ask the user to rephrase |
| `warnings` | machine-readable problems, see below |
| `source` | `rules`, `llm`, `hybrid`, `fallback` (LLM wanted but unavailable) |

### Slot formats
`doctor` canonical directory name (`"Dr. Anita Rao"`) · `specialty` canonical (`"Cardiology"`) ·
`service` canonical (`"ECG"`) · `date` ISO `YYYY-MM-DD` · `time` 24h `HH:MM` ·
`weekday` lowercase (`"saturday"`, only for recurring questions like hours). Unknown = `null`.

### Warnings Member 2 must handle
| warning | meaning | suggested reaction |
|---|---|---|
| `unknown_doctor:<text>` | named doctor not in directory (slot is `null`) | `Action.INVALID_INPUT`, `problem="unknown_doctor"`, `detail=<text>` |
| `date_in_past:<iso>` | date kept but before today | `INVALID_INPUT`, `problem="date_in_past"` |
| `invalid_date:` / `invalid_time:` | unparseable (slot is `null`) | `INVALID_INPUT` |
| `date_too_far:<iso>` | > 1 year ahead | your choice |
| `doctor_specialty_mismatch:<doc>\|<spec>` | contradictory | ask which one |
| `llm_failed:*`, `llm_not_configured` | degraded mode | none required |
| `possible_prompt_injection`, `input_truncated` | informational | log it |

### Intent semantics
* `modify_booking` = correction of something already in the conversation ("actually Friday").
  Apply the new slot values over the old ones and re-check availability.
* `book_appointment` also covers *supplying details* during a booking ("Friday at 4pm").
* `emergency` → always reply with `Action.EMERGENCY_REDIRECT`; do not continue any flow.

## 2. Rendering — Member 2 calls this to produce the reply text

```python
from clinic_assistant.llm.render import Responder
from clinic_assistant.schemas import Action, RenderRequest

responder = Responder()
out = responder.render(RenderRequest(action=Action.BOOKING_CONFIRMED, facts={...}, user_text=text))
reply = out.text            # RenderResult(text, used_llm, grounded, warnings, latency_ms)
```

The reply may state **only** what is in `facts`. Dates are ISO, times `HH:MM`; the renderer
formats them for humans.

| `Action` | `facts` keys |
|---|---|
| `greet` | `clinic_name` |
| `answer_directory` | `entries: [{name, specialty, days:[…]}]` or `{service}`; `not_found: bool` |
| `answer_hours` | `weekday`, `hours` (`"09:00-13:00"`), `closed: bool` |
| `ask_missing_slot` | `missing: ["date", …]` (first is asked), `have: {doctor, specialty, date, time}` |
| `confirm_booking` | `doctor`, `specialty`, `date`, `time` |
| `booking_confirmed` | `doctor`, `date`, `time`, `booking_id` |
| `offer_alternatives` / `slot_unavailable` | `requested: {doctor,date,time}`, `alternatives: [{doctor,date,time}]` |
| `correction_applied` | `changed: {...}`, `current: {doctor,specialty,date,time}` |
| `invalid_input` | `problem` (`date_in_past`, `unknown_doctor`, `invalid_time`, `invalid_date`), `detail` |
| `out_of_scope`, `clarify`, `error` | — |
| `emergency_redirect` | optional `emergency_number` |

Always template-only (never LLM): `emergency_redirect`, `error`.

## 3. What Member 1 needs from the others
* **Member 3**: keep `data/clinic_directory.json` keys `doctors[].name/specialty`, `specialties[].name/synonyms`,
  `services[].name/synonyms` — the NLU's entity dictionary is built from them (add a doctor → NLU learns it).
* **Member 4**: construct `NLUEngine()` / `Responder()` once; both read `.env`. Never log the API key.

## 4. Dialogue manager (Member 2) — Member 4 calls this

```python
from clinic_assistant.dialogue import DialogueManager
from clinic_assistant.dialogue.memory import SQLiteStore   # optional; default is in-memory

dm = DialogueManager(store=SQLiteStore("data/sessions.db"))   # build once at app start
turn = dm.handle(user_text, session_id=user_session_id)       # -> TurnResult, never raises
show(turn.reply)
```
`TurnResult` also carries `intent`, `action`, `facts`, `phase`, `slots`, `pending_action`,
`notes` (why the policy decided), `nlu_source`, `used_llm_render`, `grounded`, and
`latency_ms = {nlu, policy, render, total}` — log these for evaluation.
`dm.reset(session_id)` clears a conversation; `dm.get_state(session_id)` shows it.

Patient details: `ask_missing_slot` may ask for `patient_name` or `phone`. Facts for
`confirm_booking`, `booking_confirmed` and `correction_applied` include `patient_name` and
`phone`, where `phone` is always masked (`******3210`). `invalid_input` adds the problems
`invalid_name` and `invalid_phone`.

New actions added by Member 2:
* `ask_what_to_change` — facts `current: {doctor,specialty,date,time}`, `rescheduling: bool` (user said "no" to a read-back).
* Cancellation, all with `booking: {booking_id, doctor, specialty, date, time}` where relevant: `confirm_cancel`, `booking_cancelled`, `cancel_aborted` (`booking` may be null), `choose_booking` (`bookings: [...]`), `no_booking`, `flow_abandoned` (`rescheduling: bool`).
* `suggest_times` — facts `period`, `have: {doctor,specialty,date}`, `options: [{doctor,date,time}]` (user answered "morning"/"afternoon"/"anytime").
* `offer_alternatives` may now carry date-only options `[{doctor,specialty,date}]` when the doctor doesn't work the requested day.

## 5. Backend (Member 3) — the dialogue manager calls this

`clinic_assistant/backend/service.py::ClinicDB` implements `dialogue/backend.py::ClinicBackend` and is
the `DialogueManager` default: `ClinicDB(directory_path, db_path="data/bookings.db", today=None)`.
`dialogue/backend_stub.py` remains as an in-memory reference used by the dialogue tests.
`check()` and `book()` raise `InvalidRequest` (a `ValueError`) for malformed or past dates, malformed
times and, in `book()`, unknown doctors, off-grid times or a non-10-digit phone.
Extras: `search(query, k=3) -> [{text, source, score}]` (directory/FAQ retrieval with citation) and
`bookings(session_id=None)` (active bookings, phone masked).

| method | returns |
|---|---|
| `clinic_name()` | `"CityCare Clinic"` |
| `specialty_of(doctor)` | canonical specialty or `None` |
| `directory(doctor=, specialty=, service=)` | `[{name, specialty, days}]` or `[{service}]`; `[]` = not found |
| `hours(weekday)` | `"09:00-17:00"` or `None` (closed) |
| `check(doctor, specialty, date, time)` | `Availability(available, doctor, specialty, reason, alternatives=[{doctor,date,time}])`; `doctor=None` means any doctor of `specialty` |
| `book(doctor, date, time, session_id, service=, patient_name=, phone=)` | booking reference like `CC-1001`; raise `SlotTaken` if no longer free. `phone` is the full 10-digit number: store it, never log it |
| `cancel(booking_id)` | `True` if the booking existed and its slot is released, else `False`. Used for cancellations and when a booking is rescheduled |

`reason` values: `already_booked`, `doctor_not_working`, `clinic_closed`, `outside_hours`, `no_doctor_for_specialty`.
