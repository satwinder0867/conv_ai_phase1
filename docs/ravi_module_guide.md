# Ravi Kumar module guide (Member 3): backend and data

Read it once from start to finish. After that, use it to look things up while explaining the code in the viva or video.

## 0. Where this module sits

```
 DialogueManager ─► DialoguePolicy.decide()
                          │  clinic_name · specialty_of · directory · hours
                          │  check(doctor, specialty, date, time) · book(...) · cancel(id)
                          ▼
              ┌──────────── ClinicDB (clinic_assistant/backend/service.py) ────────────┐
              │  validate.py ── rejects bad doctor / date / time / phone / booking id   │
              │  directory.py ◄── data/clinic_directory.json (doctors, hours, FAQ)      │
              │  slot engine ── 30-minute slots, working days, seeded busy, bookings     │
              │  store.py ──► data/bookings.db (SQLite, one active booking per slot)    │
              │  retrieval.py ── keyword search over directory + FAQ, with source       │
              └─────────────────────────────────────────────────────────────────────────┘
```

The dialogue manager (Member 2) decides **what** to do; this module answers **whether it is
possible** and records the result. It never writes reply text and never reads the user's message.
`ClinicDB` implements the `ClinicBackend` Protocol in `dialogue/backend.py`, so it replaced the
stub without any change to the dialogue code. It is the default backend in `DialogueManager`.

### Design principles (worth saying in the video)
1. **Contract first.** Method names, return shapes and `reason` values follow `docs/interfaces.md` exactly, so the policy, renderer and tests work unchanged.
2. **The database enforces the rule.** A partial unique index on `(doctor, date, time) WHERE status='active'` makes a double booking impossible even if two sessions book at the same moment.
3. **Never trust the caller.** Every `check()` and `book()` re-validates its inputs, even though the NLU and policy already did.
4. **Data-driven.** Doctors, specialties, services, hours, demo busy slots and FAQ all live in one JSON file. Adding a doctor there also teaches the NLU (Member 1's gazetteer reads the same file).
5. **Synthetic data only.** No real clinic, doctor or patient data; phone numbers are stored but never logged and are masked when listed.

---

## 1. `data/clinic_directory.json`: the clinic

| Key | Content |
|---|---|
| `clinic` | name `CityCare Clinic`; `hours` per weekday (`"09:00-17:00"`, Saturday `"09:00-13:00"`, Sunday `null` = closed) |
| `specialties` | 6 specialties with synonyms ("heart doctor" → Cardiology) |
| `doctors` | 9 doctors: `name`, `specialty`, working `days`. Dermatology, General Medicine and Pediatrics have two doctors each, so "any dermatologist" has a fallback |
| `services` | 7 services with synonyms (ECG, X-Ray, Ultrasound, Physiotherapy, …) |
| `seed_busy` | recurring taken slots for demos: Dr. Anita Rao on Fridays at 10:00 and 10:30, Dr. John Dsouza on Tuesdays at 11:00 |
| `faq` | 6 question/answer pairs used by retrieval (parking, payment, arrival time, …) |

The original keys (`doctors[].name/specialty/days`, `specialties[].name/synonyms`,
`services[].name/synonyms`, `clinic.hours`) were kept; the NLU depends on them.

## 2. `backend/directory.py`: lookups

`Directory(path)` loads the JSON once.

| Method | Returns |
|---|---|
| `clinic_name()` | `"CityCare Clinic"` |
| `specialty_of(doctor)` | the doctor's specialty, or `None` for an unknown name |
| `doctors_in(specialty)` | all doctor names of a specialty, in file order |
| `works_on(doctor, weekday)` | whether the doctor works that weekday |
| `hours(weekday)` | `"HH:MM-HH:MM"` or `None` when closed |
| `lookup(doctor=, specialty=, service=)` | `[{name, specialty, days}]` or `[{service}]`; `[]` when nothing matches. These entries become the `answer_directory` facts |

## 3. `backend/service.py`: `ClinicDB`

`ClinicDB(directory_path, db_path=":memory:", today=None, seed_busy=None)`
* `db_path`: the SQLite file; the app uses `data/bookings.db` (`BOOKINGS_DB_PATH` in `.env`), tests use `:memory:` or a temp file.
* `today`: ISO date that defines "the past"; the manager passes its own pinned date, so demos with `--today` stay consistent. Default is the real date.

### Availability: `check(doctor, specialty, date, time) -> Availability`
1. Validate: malformed or past date, or malformed time → `InvalidRequest`.
2. Candidates: the named doctor, or every doctor of `specialty` when `doctor=None`. None → `reason="no_doctor_for_specialty"` (also covers an unknown doctor).
3. For each candidate, `_why_not()` checks in this order:

| Check | `reason` |
|---|---|
| Clinic has no hours that weekday | `clinic_closed` |
| Time before opening, slot would end after closing, or not on the 30-minute grid | `outside_hours` |
| Weekday not in the doctor's `days` | `doctor_not_working` |
| In `seed_busy`, or an active booking exists in SQLite | `already_booked` |

4. The first free candidate wins → `available=True` with that doctor and specialty.
5. Otherwise the most general reason is reported and `find_alternatives()` is attached.

### `find_alternatives(cands, day, time)`
Up to **3** options `{doctor, date, time}`: the two nearest free times on the same day (by
distance from the requested time), then the closest free slot on each following day, searching
up to 14 days ahead. Example: Dr. Rao, Friday 10:00 (seeded busy) → Friday 09:30, Friday 09:00,
Monday 10:00.

### Booking: `book(doctor, date, time, session_id, service=, patient_name=, phone=) -> "CC-1001"`
1. Validate: unknown doctor, malformed or past date, malformed or off-grid time, phone not 10 digits → `InvalidRequest`.
2. `_why_not()` again; any reason → `SlotTaken`.
3. Insert into SQLite. If the unique index rejects it (another session got there first) → `SlotTaken`. The policy catches this, re-checks and offers alternatives.
4. Log the reference, doctor, date and time. The phone is never logged.

`cancel(booking_id)` marks the booking `cancelled`, which frees the slot; `False` for an unknown,
malformed or already cancelled reference. Rows are never deleted, so history is kept.
`bookings(session_id=None)` lists active bookings with the phone masked (`******3210`).
`services()` lists all service names. `search(query)` is described in section 6.

## 4. `backend/store.py`: SQLite

```sql
bookings(id INTEGER PRIMARY KEY AUTOINCREMENT, doctor, date, time, session_id,
         service, patient_name, phone, status DEFAULT 'active', created_at)
UNIQUE INDEX one_active_booking_per_slot ON bookings(doctor, date, time) WHERE status='active'
```
* Booking reference = `CC-` + (`id` + 1000), so the first booking is `CC-1001`.
* Standard-library `sqlite3`, parameterised queries only (no SQL injection), one lock per connection so it is safe under Streamlit's threads.
* The `.db` file is git-ignored; delete it to start with an empty calendar.

## 5. `backend/validate.py`: input safety

| Function | Rejects (raises `InvalidRequest`, a `ValueError`) |
|---|---|
| `parse_date(iso, today)` | not `YYYY-MM-DD`, impossible dates (`2026-13-40`), dates before `today` |
| `check_time(hhmm, on_grid)` | not `HH:MM` 00:00–23:59; with `on_grid`, minutes not a multiple of 30 |
| `check_phone(phone)` | anything other than 10 digits; the number is not put in the error message |
| `booking_number(id)` | returns `None` for anything not shaped `CC-<digits>` |

## 6. `backend/retrieval.py`: optional retrieval

`build_index()` turns the directory into short passages: one per doctor, one per service, one
for opening hours and one per FAQ entry, each with a `source` such as
`clinic_directory.json#faq[1]` or `clinic_directory.json#doctors[0]`.
`search(query, k=3)` ranks passages by word overlap with the query (stop words removed) and
returns `[{text, source, score}]`, so any answer built from it can cite where it came from.
It is available as `ClinicDB.search()`; the dialogue policy does not call it yet.

## 7. Tests: `tests/test_backend.py` (23 tests)
* Directory: lookups by name, specialty and service, unknown doctor, list of services, hours including closed Sunday.
* Availability: free slot, seeded busy slot with alternatives, any doctor of a specialty, closed day (Sunday), Saturday after 13:00, off-grid time, doctor not working that day, unknown doctor or specialty.
* Booking: reference `CC-1001`, slot then taken, double booking raises `SlotTaken`, cancel frees the slot, unknown or malformed references, bookings survive re-opening the database, phone masked.
* Input safety: unknown doctor, past date, impossible date, invalid time, off-grid time, bad phone at `book()`; past or malformed date and time at `check()`.
* Retrieval: FAQ hit with its source, no hit for nonsense.
* End to end: a full booking through `DialogueManager` lands in the SQLite store.

Run them with `pytest -q tests/test_backend.py`. For the demo, use
`python scripts/chat.py --mode rules --today 2026-12-07`: "book Dr Rao on Wednesday at 3pm"
shows a booking; "book Dr Rao on Friday at 10am" shows a conflict with alternatives.

## 8. Known limitations (for the report)
* Availability is synthetic: fixed 30-minute slots, one clinic, every doctor works the clinic's full hours on their days, no holidays or breaks.
* `seed_busy` slots are taken every week and cannot be cancelled; they exist only to demonstrate the conflict path.
* No authentication or patient records: anyone with a booking reference could cancel it if the dialogue allowed it.
* Retrieval is keyword overlap, not semantic search; paraphrases with no shared words are missed.
* SQLite suits one server process; a multi-server deployment would need a shared database (Phase II).
