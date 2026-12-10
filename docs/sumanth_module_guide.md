# Sumanth T P module guide (Member 2): dialogue management

Read it once from start to finish. After that, use it to look things up while explaining the code in the viva or video.

## 0. Where this module sits

```
 user text ─► NLUEngine.parse(text, context) ─► ParseResult (this turn's intent + slot delta)
                       ▲                               │
                       │ state.to_context()            ▼
              ┌────────┴──────────── DialogueManager.handle() ─────────────────┐
              │  SessionStore  ◄──load/save──  DialogueState                    │
              │                                    │                            │
              │                     DialoguePolicy.decide(state, parse)         │
              │                        │ merge · validate · fill · correct      │
              │                        ▼                                        │
              │                 ClinicBackend (Member 3): check / book / cancel │
              └────────────────────────┬───────────────────────────────────────┘
                                       ▼ Decision(action, facts)
                         Responder.render() ─► reply text  ─► TurnResult (+ trace)
```

The NLU (Member 1) reports what was said **in one turn**. This module turns that into a
conversation. It remembers values from earlier turns, works out what is still missing, applies
corrections, checks with the backend and picks the next `Action`. It never writes reply text
and never reads clinic data directly.

### Dialogue states (`Phase`)
```
IDLE ──book──► COLLECTING ──slot free + name + phone──► AWAITING_CONFIRMATION ──"yes"──► BOOKED
                  ▲   │                            │   ▲                            │
                  │   └──slot taken──► CHOOSING_ALTERNATIVE ──pick──┘               │
                  └──── "no" / invalid value ◄─────┘          correction ("make it 11am")
                                                              = reschedule ◄────────┘

BOOKED ──"cancel my appointment"──► AWAITING_CANCEL_CONFIRMATION ──"yes"──► cancelled
   │                                     ▲            └──"no"──► BOOKED (kept)
   └── several bookings ──► CHOOSING_BOOKING ──pick──┘
```
"Never mind", "stop" or "cancel" during a booking abandons it and returns to IDLE (or BOOKED
if other bookings exist).

### Design principles (worth saying in the video)
1. **Deterministic policy.** No model call, so every decision can be unit-tested and explained. The LLM only appears in the NLU and the renderer.
2. **Delta merge.** Slots from a new turn overwrite old values one field at a time. Fields the user didn't mention stay as they were, which is what keeps context.
3. **Guardrails before tools.** A value the NLU flagged (past date, unknown doctor) is never merged and never reaches the backend.
4. **A failed turn never corrupts memory.** State is saved only after a successful turn. On an exception the manager reloads the last saved copy.
5. **Backend behind an interface.** `ClinicBackend` is a Protocol, so Member 3's real backend replaces the stub without changes here.

---

## 1. `dialogue/state.py`: what is remembered

| Item | Explanation |
|---|---|
| `Phase` | The 7 states above. `settle()` returns to BOOKED if any booking is active, else IDLE. |
| `BookingSlots` | The merged booking in progress: doctor, specialty, service, date, time, `patient_name`, `phone`. `missing()` returns the appointment slots still empty, in asking order: (doctor **or** specialty) → date → time. `missing_patient()` returns the patient details still empty. `public()` returns the dict shape the renderer expects, with the phone masked. |
| `Booking` | A booking, including the patient's name and full phone. `status` is `confirmed`, `cancelled` or `rescheduled`. `summary()` gives the renderer facts (no patient details). |
| `mask_phone()` | `9876543210` → `******3210`. Used for every reply, trace and debug view. |
| `DialogueState` | Phase, slots, `pending_slot` (what we last asked for), `auto_doctor`, `alternatives` offered, `reschedule_of`, `cancel_target` and `cancel_options` (cancellation in progress), `bookings`, `history` (last 20 turns), `last_intent`, `clarify_streak`. |
| `pending_action()` | Maps the state to the NLU contract string: `awaiting_confirmation`, `awaiting_choice` or `awaiting_slot:<name>`. |
| `to_context(today)` | Builds the read-only `ConversationContext` the NLU receives. This is how "Friday" gets read as the date of the booking in progress. |
| `reset_flow()` | Forgets the booking in progress. History, past bookings and the patient's name and phone are kept, so a second booking doesn't ask for them again. |
| `redacted()` | The state as a dict with phones masked; used by the chat CLI's `/state`. |

`auto_doctor`: when the user asks for "a cardiologist", the backend picks a doctor. That doctor
is not something the user asked for, so a later "make it Friday" can move to another doctor
of the same specialty.

## 2. `dialogue/policy.py`: the decision logic

`decide(state, parse, today, text) -> Decision(action, facts, notes)` runs these steps in order:

| Step | Rule |
|---|---|
| 1. Safety | `emergency` → `reset_flow()` and `EMERGENCY_REDIRECT`. Checked before anything else. |
| 1b. Patient details | `_patient_details()`: when the name or phone is being asked for, or is stated explicitly ("my number is …", "my name is …") during a booking, store it and continue. Messages that carry a date/time, or a doctor instead of a name, go down the normal booking path. |
| 2. Pick by position | While choosing an alternative, "the second one", "option 2" or "2" selects it (`_ordinal`). A plain "yes" works only when exactly one option was offered. |
| 3a. Time-of-day answer | Asked for a time and got "morning" / "afternoon" / "anytime" → `_suggest_times()` lists up to 3 free slots in that window (`SUGGEST_TIMES`). If days were on offer, the first offered day is used. |
| 3. Not understood | When the NLU gives up: if a booking is in progress and the text is a date or time, read it as that slot (`_recover_slot_answer`, expected-slot biasing). A bare hour counts too when we asked for a time: "morning 10" → 10:00, "4" → 16:00 (`_bare_hour`). During a read-back, the recovered value counts as a correction. Otherwise reply `CLARIFY` and keep the state. |
| 4. Dispatch | greeting, out of scope, hours, directory, confirm, deny, book or modify. |

Booking path, `_task(state, parse, correction)`:
1. If `BOOKED`: a correction means **reschedule** (reload the booked slots and remember `reschedule_of`). A new booking request starts fresh.
2. A correction with nothing in progress is treated as a normal booking request.
3. Guardrails: `date_in_past` and `date_too_far` dates are removed from the delta. If doctor and specialty conflict, the doctor is kept.
4. `_merge()` overlays the delta and keeps doctor and specialty consistent (a new specialty drops a doctor from the old one). It returns what changed.
5. If a blocking warning exists: return `INVALID_INPUT`, set `pending_slot` to the field to ask for again, and keep the valid values from the same message.
6. "change it" with no value → `ASK_WHAT_TO_CHANGE`.
7. Otherwise call `_advance()`.

`_advance(state, changed)` moves the booking forward as far as the slots allow.
First, as soon as a date is known, `_day_unavailable()` checks the clinic is open and the
doctor (or any doctor of the specialty) works that weekday; if not, it offers the next 3
working days (`OFFER_ALTERNATIVES` with date-only options) instead of asking for a time.
Then: missing slot → `ASK_MISSING_SLOT`; else `backend.check()`. If the slot is free and the
patient's name or phone is missing, ask for it (`ASK_MISSING_SLOT` with `patient_name` /
`phone`); personal details are never asked for a slot that can't be booked. Otherwise
`CONFIRM_BOOKING` (or `CORRECTION_APPLIED` after a change). Not available →
`OFFER_ALTERNATIVES` (up to 3), or `SLOT_UNAVAILABLE` if there are none.

### Patient name and phone
| Rule | Detail |
|---|---|
| Name | Prefixes like "my name is", "I am", "this is" are stripped; 2–50 letters, spaces, `.`, `'` or `-`; title-cased. Rejected: digits, "Dr …", words like "book" or "tomorrow" → `INVALID_INPUT` `invalid_name`. |
| Name or doctor? | During a booking, a bare full name that is not made only of the matched doctor's names ("Priya Sharma", not Dr. Priya Nair; "Rahul Verma", not Dr. Rohan Verma) is taken as the patient's name and the doctor is kept (`_stray_doctor`, note `ignored_doctor:…`). A first name alone ("book for anita") or a full doctor name ("Rohan Verma") still selects the doctor. |
| After a directory answer | When the last reply named exactly one doctor ("which doctors are there for cardiology"), a booking that follows without a doctor ("book on Wednesday at 3pm") uses that doctor (`_from_directory_answer`). |
| Phone | Indian mobile: 10 digits starting 6–9; `+91`, a leading `0`, spaces and dashes are accepted. Anything else → `INVALID_INPUT` `invalid_phone`, and the question is asked again. |
| Both at once | "Priya Sharma, 9876543210" fills both. |
| Corrections | "actually my number is 91234 56789" at the read-back → `CORRECTION_APPLIED` with the masked new number. |
| Privacy | Full numbers stay in the session state and the booking record only. Replies, `TurnResult`, the CLI and LLM prompts see `******3210`; the LLM is told never to reveal more digits. Use synthetic names and numbers in tests, transcripts and the video. |

### Cancelling
`_cancellation()` runs right after the emergency check. The NLU has no cancel intent (it reads
"cancel my booking" as `deny`), so cancellation is recognised from the wording; the NLU's date
and doctor slots still help pick the booking.

| Situation | Behaviour |
|---|---|
| "cancel my appointment" with one active booking | Read it back with its reference → `CONFIRM_CANCEL`. Cancelling is irreversible, so nothing happens without a yes. |
| "yes" | `backend.cancel()` releases the slot, the booking becomes `cancelled` → `BOOKING_CANCELLED`. |
| "no" | → `CANCEL_ABORTED`; the booking stays. |
| Several active bookings | → `CHOOSE_BOOKING` with a numbered list; "the second one", a date or a doctor picks one. |
| "cancel CC-1002", "cancel my appointment on Wednesday", "… with Dr Nair" | The reference, date or doctor narrows it to one booking. |
| No matching active booking, or an unknown or already cancelled reference | → `NO_BOOKING`. |
| "never mind", "stop", "cancel", "forget it" while a booking is in progress | → `FLOW_ABANDONED`; nothing is booked. When it was a reschedule, the original booking is kept. |
| Any other message while confirming or choosing | Leaves cancel mode and is handled normally. |

`_confirm`: books through the backend. If the slot was taken in the meantime (`SlotTaken`), it
runs the check again and offers alternatives. When rescheduling, it cancels the old booking and marks it `rescheduled`.
`_deny`: keeps the details and returns `ASK_WHAT_TO_CHANGE`.

`notes` explains every decision (`changed:date`, `rejected:date_in_past`,
`chose_alternative:2`, `booked:CC-1001` and so on). They are shown by `scripts/chat.py --debug`
and are useful for evaluation logs.

## 3. `dialogue/manager.py`: one turn, end to end

`DialogueManager.handle(text, session_id) -> TurnResult`
1. Load the state (or create a new one) → `nlu.parse(text, state.to_context())`.
2. `policy.decide()`. If it raises, reload the saved state and use `Action.ERROR`.
3. `responder.render()`. If it raises, use the error template.
4. Add to the history. Update `last_intent` (unless the turn was `unknown`, so a garbled message doesn't wipe the context). Save.
5. Return a `TurnResult`: the reply plus intent, action, facts, phase, slots, notes, and latency per stage (`nlu`, `policy`, `render`, `total`).

Every collaborator (NLU, responder, backend, store, `today`) can be injected, which is how the
tests run with no network and fixed dates.

## 4. `dialogue/memory.py`: conversation memory

`InMemoryStore` (a dict of JSON strings) and `SQLiteStore` (table `sessions(session_id,
state_json, updated_at)`, upsert, thread-safe, standard-library `sqlite3`). States are stored as
JSON rather than live objects, so each turn works on a fresh copy. Each `session_id` is
isolated, which means multiple users are supported.

## 5. `dialogue/backend.py` and `backend_stub.py`

`ClinicBackend` is the contract Member 3 implements: `clinic_name`, `specialty_of`,
`directory`, `hours`, `check → Availability(available, doctor, reason, alternatives)`,
`book(..., patient_name=, phone=) → id | SlotTaken`, `cancel`.
`DirectoryBackend` is a **stub** so the conversation can run now. It uses 30-minute slots
within opening hours, each doctor's working days, demo busy slots (`SEED_BUSY`: Dr. Rao on
Fridays at 10:00 and 10:30), and in-memory bookings `CC-1001…` with their patient details.

## 6. Tests: `tests/test_dialogue.py` (71 tests)
Most tests start as a returning patient (a synthetic name and phone are on file), so they reach
the read-back directly; the patient-detail tests start with no details.
* Five use cases: directory question, opening hours, multi-turn slot filling into a booking, correction before confirmation, unavailable slot → alternatives → pick → book.
* Behaviour: reschedule after booking, new booking after booking, "no" at the read-back, bare `10:30` recovered, a directory question in the middle of a booking, a specialty change, sessions isolated, SQLite memory surviving a restart.
* Found in the Prayogshala run: the doctor's working day is checked before asking for a time, picking an offered day, bare-hour answers ("morning 10", "4"), time-of-day answers, and a time of day with no free slots.
* Patient details: asked only after the slot is free, name and phone in one message, invalid phone numbers and names rejected, "Dr Nair" while the name is asked is treated as a doctor change, phone correction at the read-back, details kept for the next booking, phone masked in the redacted state.
* Cancelling: confirmation then a freed slot, "no" keeps the booking, choosing among several bookings, picking by reference, date or doctor, no bookings, unknown or already cancelled reference, abandoning a booking with "never mind" / "cancel" / "stop" / "forget it", abandoning a reschedule keeps the original, another question or an emergency during cancel confirmation.
* Negative and edge cases: past date, unknown doctor, emergency in the middle of a booking, gibberish, out-of-scope question, closed day, "yes" with nothing pending, slot taken between check and book, backend crash.

Run them with `pytest -q tests/test_dialogue.py`, or try the flow yourself with `python scripts/chat.py --mode rules --debug`.

## 7. Changes to the shared contract
Added eight actions, each with a template and LLM guidance. No existing action changed.
`ASK_MISSING_SLOT` can now ask for `patient_name` and `phone`; `CONFIRM_BOOKING`,
`BOOKING_CONFIRMED` and `CORRECTION_APPLIED` read back the patient's name and masked phone;
`INVALID_INPUT` has two new problems, `invalid_name` and `invalid_phone`.
* `ASK_WHAT_TO_CHANGE` (facts: `current`, `rescheduling`): the reply after the user says "no" to a read-back.
* Cancellation (facts: `booking: {booking_id, doctor, specialty, date, time}`): `CONFIRM_CANCEL`, `BOOKING_CANCELLED`, `CANCEL_ABORTED` (booking may be `null`), `CHOOSE_BOOKING` (facts: `bookings: [...]`), `NO_BOOKING`, and `FLOW_ABANDONED` (facts: `rescheduling`).
* `SUGGEST_TIMES` (facts: `period`, `have`, `options: [{doctor, date, time}]`): free slots after "morning" / "afternoon" / "anytime".

## 8. Known limitations (for the report)
* Only bookings made in the current conversation can be cancelled; there is no lookup of past bookings by phone number (Phase II, with the real backend).
* Cancellation is recognised from words like "cancel" and "call off", because the NLU has no cancel intent; unusual phrasings may need the LLM path.
* A vague slot answer the rules can't resolve ("the later one", "same time next week") still depends on the LLM path of the NLU. In rules-only mode the assistant asks the user to rephrase.
* The backend is a stub: availability is synthetic and bookings disappear on restart until Member 3's backend is plugged in.
* Only Indian mobile numbers are accepted, and names are not checked against any record (there is no patient database in Phase I).
* `clarify_streak` is tracked but no hand-off happens after repeated failures yet.
