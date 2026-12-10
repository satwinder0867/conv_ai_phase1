# Merge notes: vivek-task into main

Merged on 9 December 2026. This note records what failed after the merge and what was changed.

## What was merged

Vivek's branch `vivek-task` (8 commits) adds:

- `clinic_assistant/api/`: FastAPI app, request/response models, API settings
- `scripts/serve.py`: starts the API
- `web/`: the chat page (HTML, CSS, JS)
- `scripts/eval_dialogue.py` and `data/dialogue_scenarios.jsonl`: end-to-end dialogue evaluation
- `tests/test_api.py`, `tests/test_eval_dialogue.py`
- `fastapi`, `uvicorn` and `httpx` in `requirements.txt`

Git reported no conflicts. Vivek only added new files (plus three lines in `requirements.txt`), and none of them had been changed on `main` by Ravi or Sumanth.

## What failed after the merge

Running `pytest` on the merged code gave 6 failures out of 256 tests:

| Test | Failure |
|---|---|
| `test_api.py::test_directory_lists_doctors_and_hours` | expected 6 doctors, got 9 |
| `test_eval_dialogue.py` scenarios UC3, UC4, UC5, UC6, E3 | unexpected `offer_alternatives`, `ask_missing_slot` or `clarify` actions; booking references other than `CC-1001`; wrong time slots |

### Cause 1: tests shared one bookings database

Vivek wrote his API and eval code while the dialogue manager still used the in-memory stub backend. After Ravi's backend was added, `DialogueManager` defaults to `ClinicDB`, which stores bookings in the file `data/bookings.db`.

Vivek's tests and eval build that default backend, so:

- every test run wrote real bookings into `data/bookings.db` (4 rows were found in it);
- each scenario is meant to start fresh and expect the reference `CC-1001`, but earlier scenarios had already taken slots and used up reference numbers, so later ones got alternatives or `CC-1002` and so on;
- the results also depended on what earlier runs had left in the file, so they changed from run to run (6 failures on a clean file, 7 on the next run).

### Cause 2: a hard-coded doctor count

`test_directory_lists_doctors_and_hours` asserted 6 doctors. Ravi extended `data/clinic_directory.json` to 9 doctors, so the assertion was out of date.

## What was changed

All in commit "Isolate API tests and dialogue eval from the bookings database". No application code was changed.

| File | Change |
|---|---|
| `tests/test_api.py` | Settings now use an in-memory bookings database (`bookings_db_path=Path(":memory:")`); doctor count 6 to 9 |
| `tests/test_eval_dialogue.py` | Same in-memory database for each scenario run |
| `scripts/eval_dialogue.py` | Same, so running the evaluation no longer reads or writes `data/bookings.db` |

After the change: 256 passed, and no `.db` file is created by the tests or the eval.

## Things to know

- `scripts/eval_dialogue.py` still reports two scenarios as failing, K1 ("Book Dr Rao yesterday") and K2 (a name reply picking the wrong doctor). They are labelled `known_defect` in the scenario file and are excluded from the headline numbers. They were not touched in this merge.
- **Update:** both were fixed afterwards (commits 9d02749 and 919f420) and are now the edge-case scenarios E7 and E8. K3, the surname clash added later, is fixed as well and is now E9. The evaluation passes all 15 scenarios (45 runs) in rules mode; reply checks accept alternative wordings (`"passed|in the past"`) so LLM rewording is not counted as a failure.
- `scripts/serve.py` and the web UI use the real `data/bookings.db`, which is intended: bookings made through the UI persist. Delete the file to start with an empty calendar.
- If new tests build the API or the dialogue manager with default settings, they should use an in-memory bookings database in the same way.
