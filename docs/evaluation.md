# Dialogue evaluation

Mode `rules`, 3 repeat(s), today fixed at 2026-12-07, commit `0c7a206`, run 2026-12-10T21:37:19.
LLM: off. Python 3.12.13, FastAPI 0.166.0, Pydantic 2.14.4.
Command: `python scripts/eval_dialogue.py --mode rules --repeats 3`

## Headline (use cases and edge cases)

| Metric | Value |
|---|---|
| Task success | 100.0% of 45 scenario runs |
| Action accuracy | 100.0% |
| Slot accuracy | 100.0% |
| Reply checks | 100.0% |
| Turns per scenario | 2.8 |
| Replies phrased by the LLM | 0.0% |
| API round trip p50 / p95 | 1.59 / 2.67 ms |

## Latency per stage (ms)

| Stage | p50 | p95 |
|---|---|---|
| nlu | 0.14 | 0.27 |
| policy | 0.04 | 0.11 |
| render | 0.01 | 0.03 |
| total | 0.21 | 0.48 |

## Scenarios

| ID | Kind | Scenario | Turns | Passed runs |
|---|---|---|---|---|
| UC1 | use case | Directory question | 1 | 3/3 |
| UC2 | use case | Opening hours with a follow-up | 2 | 3/3 |
| UC3 | use case | Booking over several turns, asking for each missing detail | 6 | 3/3 |
| UC4 | use case | User correction keeps the other details | 5 | 3/3 |
| UC5 | use case | Unavailable slot, alternatives offered and one picked | 5 | 3/3 |
| UC6 | use case | Cancelling a booking after confirmation | 6 | 3/3 |
| E1 | edge | Date in the past is rejected | 1 | 3/3 |
| E2 | edge | Unknown doctor is rejected without losing the request | 1 | 3/3 |
| E3 | edge | Invalid phone number, then a valid one | 5 | 3/3 |
| E4 | edge | User abandons a booking in progress | 2 | 3/3 |
| E5 | edge | Emergency during a booking | 2 | 3/3 |
| E6 | edge | Medical-advice question is not answered | 1 | 3/3 |
| E7 | edge | Relative past date ('yesterday') is rejected | 1 | 3/3 |
| E8 | edge | Patient name typed while alternatives are offered keeps the doctor | 2 | 3/3 |
| E9 | edge | Patient surname shared with a doctor while alternatives are offered keeps the doctor | 2 | 3/3 |
