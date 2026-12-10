"""Dialogue manager tests: rules NLU, template replies and the stub backend, so no network.

TODAY is Monday 2026-12-07. Stub facts relied on: Dr. Anita Rao works Mon/Wed/Fri and her
Friday 10:00 and 10:30 slots are taken; the clinic is closed on Sundays and shuts at 13:00
on Saturdays.
"""
from __future__ import annotations

import pytest

from clinic_assistant.dialogue import DialogueManager
from clinic_assistant.dialogue.backend import SlotTaken
from clinic_assistant.dialogue.backend_stub import DirectoryBackend
from clinic_assistant.dialogue.memory import SQLiteStore
from clinic_assistant.dialogue.state import DialogueState, Phase
from clinic_assistant.llm.render import Responder
from clinic_assistant.nlu.hybrid import NLUEngine
from clinic_assistant.schemas import Action, Intent
from tests.conftest import TODAY


PATIENT = {"patient_name": "Test Patient", "phone": "9876543210"}
KNOWN_SESSIONS = ("default", "s1", "p")


def make_dm(settings, backend=None, store=None, known_patient=True) -> DialogueManager:
    """Deterministic manager: no LLM anywhere, fixed date. With `known_patient`, the test
    sessions start with a synthetic patient on file so flows go straight to the read-back."""
    dm = DialogueManager(
        nlu=NLUEngine(settings, client=None, mode="rules"),
        responder=Responder(settings, client=None),
        backend=backend or DirectoryBackend(settings.directory_path),
        store=store,
        settings=settings,
        today=TODAY,
    )
    if known_patient:
        for sid in KNOWN_SESSIONS:
            if dm.store.load(sid) is None:
                state = DialogueState(session_id=sid)
                state.slots.patient_name = PATIENT["patient_name"]
                state.slots.phone = PATIENT["phone"]
                dm.store.save(state)
    return dm


@pytest.fixture
def dm(settings) -> DialogueManager:
    return make_dm(settings)


def run(dm, *texts, sid="s1"):
    """Send several messages in one session and return every TurnResult."""
    return [dm.handle(t, session_id=sid) for t in texts]


def test_uc1_directory_question(dm):
    r = dm.handle("who is the dermatologist")
    assert r.action == Action.ANSWER_DIRECTORY
    assert r.facts["entries"][0]["name"] == "Dr. Vikram Mehta"
    assert "Dr. Vikram Mehta" in r.reply


def test_uc2_opening_hours(dm):
    sat, sun = run(dm, "what are your hours on Saturday", "and on Sunday?")
    assert sat.action == Action.ANSWER_HOURS and sat.facts["hours"] == "09:00-13:00"
    assert sun.facts["closed"] is True and "closed" in sun.reply.lower()


def test_uc3_multi_turn_slot_filling_and_booking(dm):
    r1, r2, r3, r4 = run(dm, "I want to book an appointment with a cardiologist",
                         "Wednesday", "3pm", "yes")
    assert r1.action == Action.ASK_MISSING_SLOT and r1.facts["missing"] == ["date", "time"]
    assert r1.pending_action == "awaiting_slot:date"
    assert r2.action == Action.ASK_MISSING_SLOT and r2.facts["missing"] == ["time"]
    assert r2.slots["specialty"] == "Cardiology"
    assert r3.action == Action.CONFIRM_BOOKING
    assert {k: r3.facts[k] for k in ("doctor", "specialty", "date", "time")} == {
        "doctor": "Dr. Anita Rao", "specialty": "Cardiology", "date": "2026-12-09", "time": "15:00"}
    assert r4.action == Action.BOOKING_CONFIRMED and r4.facts["booking_id"].startswith("CC-")
    assert r4.phase == Phase.BOOKED.value


def test_uc4_correction_before_confirmation(dm):
    r1, r2, r3 = run(dm, "book Dr Rao on Wednesday at 3pm", "actually make it Friday", "yes")
    assert r1.action == Action.CONFIRM_BOOKING
    assert r2.action == Action.CORRECTION_APPLIED
    assert r2.facts["changed"] == {"date": "2026-12-11"}
    assert r2.facts["current"]["time"] == "15:00"
    assert r3.action == Action.BOOKING_CONFIRMED and r3.facts["date"] == "2026-12-11"


def test_uc5_unavailable_slot_offers_alternatives_and_user_picks(dm):
    r1, r2, r3 = run(dm, "book Dr Rao on Friday at 10am", "the second one", "yes")
    assert r1.action == Action.OFFER_ALTERNATIVES and r1.facts["reason"] == "already_booked"
    alts = r1.facts["alternatives"]
    assert 1 <= len(alts) <= 3 and all(a["doctor"] == "Dr. Anita Rao" for a in alts)
    assert r2.action == Action.CONFIRM_BOOKING
    assert (r2.facts["date"], r2.facts["time"]) == (alts[1]["date"], alts[1]["time"])
    assert r3.action == Action.BOOKING_CONFIRMED


def test_reschedule_after_booking_cancels_old_booking(dm):
    *_, booked, changed, rebooked = run(dm, "book Dr Rao on Wednesday at 3pm", "yes",
                                        "actually make it 11am", "yes")
    old = booked.facts["booking_id"]
    assert changed.action == Action.CORRECTION_APPLIED and "reschedule:" + old in changed.notes
    assert rebooked.facts["rescheduled_from"] == old
    state = dm.get_state("s1")
    assert [b.status for b in state.bookings] == ["rescheduled", "confirmed"]


def test_reschedule_accepts_dotted_time(dm):
    *_, changed = run(dm, "book Dr Rao on Wednesday at 3pm", "yes", "make it 2.30pm")
    assert changed.action == Action.CORRECTION_APPLIED and dm.get_state("s1").slots.time == "14:30"


def test_new_booking_after_booking_starts_fresh(dm):
    *_, r = run(dm, "book Dr Rao on Wednesday at 3pm", "yes", "I want to book an appointment")
    assert r.action == Action.ASK_MISSING_SLOT
    assert not {"doctor", "date", "time"} & set(r.facts["have"])


def test_deny_at_readback_keeps_details_and_asks_what_to_change(dm):
    _, r = run(dm, "book Dr Rao on Wednesday at 3pm", "no")
    assert r.action == Action.ASK_WHAT_TO_CHANGE
    assert r.facts["current"]["doctor"] == "Dr. Anita Rao"
    assert dm.get_state("s1").bookings == []


def test_bare_time_answer_is_recovered(dm):
    *_, r = run(dm, "book Dr Rao on Wednesday", "10:30")
    assert r.action == Action.CONFIRM_BOOKING and r.facts["time"] == "10:30"
    assert "recovered_slot_answer" in r.notes


def test_directory_question_mid_booking_keeps_the_booking(dm):
    r1, r2, r3 = run(dm, "book a cardiologist on Wednesday", "which doctors do you have", "4pm")
    assert r2.action == Action.ANSWER_DIRECTORY
    assert r2.slots["specialty"] == "Cardiology" and r2.pending_action == "awaiting_slot:time"
    assert r3.action == Action.CONFIRM_BOOKING and r3.facts["time"] == "16:00"


def test_specialty_change_drops_doctor_of_old_specialty(dm):
    _, r = run(dm, "book Dr Rao on Wednesday at 3pm", "actually I need a dermatologist instead")
    assert r.slots["specialty"] == "Dermatology"
    assert r.slots["doctor"] != "Dr. Anita Rao"


def test_specialty_request_can_use_any_doctor_of_that_specialty(settings):
    r = make_dm(settings).handle("book a general physician tomorrow at 11am")
    assert r.action == Action.OFFER_ALTERNATIVES


def test_negative_past_date_is_rejected_and_not_stored(dm):
    r = dm.handle("book Dr Rao on 2026-12-02 at 10am")
    assert r.action == Action.INVALID_INPUT and r.facts["problem"] == "date_in_past"
    assert r.slots["date"] is None and r.slots["doctor"] == "Dr. Anita Rao"
    assert r.pending_action == "awaiting_slot:date"


@pytest.mark.parametrize("text", ["book Dr Rao yesterday", "book Dr Rao last friday at 10am"])
def test_negative_relative_past_date_is_rejected(dm, text):
    r = dm.handle(text)
    assert r.action == Action.INVALID_INPUT and r.facts["problem"] == "date_in_past"
    assert r.slots["date"] is None and r.slots["doctor"] == "Dr. Anita Rao"


def test_negative_unknown_doctor_keeps_other_details(dm):
    r1, r2 = run(dm, "book with Dr. Rau tomorrow at 10am", "Dr. Mehta then")
    assert r1.action == Action.INVALID_INPUT and r1.facts["problem"] == "unknown_doctor"
    assert r1.slots["date"] == "2026-12-08" and r1.slots["time"] == "10:00"
    assert r2.action == Action.CONFIRM_BOOKING and r2.facts["doctor"] == "Dr. Vikram Mehta"


def test_negative_emergency_mid_booking_abandons_flow(dm):
    _, r = run(dm, "book Dr Rao on Wednesday at 3pm", "I have chest pain")
    assert r.action == Action.EMERGENCY_REDIRECT and "112" in r.reply
    assert r.phase == Phase.IDLE.value and r.slots["doctor"] is None


def test_edge_gibberish_mid_booking_clarifies_without_losing_state(dm):
    _, r1, r2 = run(dm, "book Dr Rao on Wednesday", "asdfgh", "3pm")
    assert r1.action == Action.CLARIFY and r1.slots["doctor"] == "Dr. Anita Rao"
    assert r2.action == Action.CONFIRM_BOOKING


def test_edge_out_of_scope_mid_booking(dm):
    _, r1, r2 = run(dm, "book Dr Rao on Wednesday", "what medicine should I take", "3pm")
    assert r1.action == Action.OUT_OF_SCOPE
    assert r2.action == Action.CONFIRM_BOOKING


def test_edge_closed_day_offers_other_days(dm):
    r = dm.handle("book Dr Nair on Sunday at 10am")
    assert r.action == Action.OFFER_ALTERNATIVES and r.facts["reason"] == "clinic_closed"
    assert all(a["date"] != "2026-12-13" for a in r.facts["alternatives"])


def test_edge_yes_with_nothing_pending(dm):
    r = dm.handle("yes")
    assert r.action == Action.CLARIFY


def test_edge_slot_taken_between_check_and_book(settings):
    backend = DirectoryBackend(settings.directory_path)
    dm = make_dm(settings, backend=backend)
    dm.handle("book Dr Rao on Wednesday at 3pm")
    backend.book("Dr. Anita Rao", "2026-12-09", "15:00", "someone-else")
    r = dm.handle("yes")
    assert r.action == Action.OFFER_ALTERNATIVES and "slot_taken_at_booking" in r.notes


def test_error_in_backend_gives_error_reply_and_keeps_state(settings):
    class Broken(DirectoryBackend):
        def check(self, *a, **k):
            raise RuntimeError("db down")

    dm = make_dm(settings, backend=Broken(settings.directory_path))
    r1 = dm.handle("book Dr Rao on Wednesday")
    r2 = dm.handle("3pm")
    assert r2.action == Action.ERROR and "went wrong" in r2.reply
    assert r2.slots == r1.slots


def test_sessions_are_isolated(dm):
    dm.handle("book Dr Rao on Wednesday", session_id="a")
    r = dm.handle("3pm", session_id="b")
    assert r.action != Action.CONFIRM_BOOKING


def test_sqlite_memory_survives_restart(settings, tmp_path):
    db = tmp_path / "sessions.db"
    make_dm(settings, store=SQLiteStore(db)).handle("book Dr Rao on Wednesday", session_id="p")
    r = make_dm(settings, store=SQLiteStore(db)).handle("3pm", session_id="p")
    assert r.action == Action.CONFIRM_BOOKING
    assert r.intent == Intent.BOOK_APPOINTMENT


def test_turn_result_has_trace_and_latency(dm):
    r = dm.handle("book Dr Rao on Wednesday at 3pm")
    assert set(r.latency_ms) == {"nlu", "policy", "render", "total"}
    assert r.nlu_source == "rules" and r.notes


def test_stub_backend_rejects_double_booking(settings):
    b = DirectoryBackend(settings.directory_path)
    b.book("Dr. Anita Rao", "2026-12-09", "15:00", "x")
    with pytest.raises(SlotTaken):
        b.book("Dr. Anita Rao", "2026-12-09", "15:00", "y")


def test_day_checked_before_asking_time(dm):
    *_, r = run(dm, "book for anita", "tomorrow")
    assert r.action == Action.OFFER_ALTERNATIVES and r.facts["reason"] == "doctor_not_working"
    assert [a["date"] for a in r.facts["alternatives"]] == ["2026-12-09", "2026-12-11", "2026-12-14"]
    assert all("time" not in a for a in r.facts["alternatives"])


def test_picking_an_offered_day_then_asks_time(dm):
    *_, r = run(dm, "book for anita", "tomorrow", "the second one")
    assert r.action == Action.ASK_MISSING_SLOT and r.facts["missing"] == ["time"]
    assert r.slots["date"] == "2026-12-11"


@pytest.mark.parametrize("answer, expected", [
    ("morning 10", "10:00"), ("10", "10:00"), ("4", "16:00"), ("afternoon 2", "14:00"),
])
def test_bare_hour_answer_when_time_was_asked(dm, answer, expected):
    *_, r = run(dm, "book Dr Rao on Wednesday", answer)
    assert r.action == Action.CONFIRM_BOOKING and r.facts["time"] == expected


def test_period_answer_lists_free_slots(dm):
    *_, r1, r2 = run(dm, "book a cardiologist on Wednesday", "afternoon", "the first one")
    assert r1.action == Action.SUGGEST_TIMES and r1.facts["period"] == "afternoon"
    assert [o["time"] for o in r1.facts["options"]] == ["12:00", "12:30", "13:00"]
    assert r2.action == Action.CONFIRM_BOOKING and r2.facts["time"] == "12:00"


def test_period_answer_while_days_offered_takes_first_day(dm):
    *_, r = run(dm, "book for anita", "tomorrow", "morning anytime")
    assert r.action == Action.SUGGEST_TIMES
    assert r.slots["date"] == "2026-12-09" and r.facts["options"][0]["time"] == "09:00"


def test_period_with_no_free_slots(settings):
    dm = make_dm(settings)
    *_, r = run(dm, "book Dr Nair on Saturday", "evening")
    assert r.action == Action.SLOT_UNAVAILABLE and r.facts["reason"] == "no_free_evening_slots"
    assert r.pending_action == "awaiting_slot:time"


@pytest.fixture
def new_dm(settings) -> DialogueManager:
    return make_dm(settings, known_patient=False)


def test_patient_details_asked_after_slot_is_free(new_dm):
    r1, r2, r3, r4 = run(new_dm, "book Dr Rao on Wednesday at 3pm", "my name is priya sharma",
                         "+91 98765 43210", "yes")
    assert r1.action == Action.ASK_MISSING_SLOT and r1.facts["missing"] == ["patient_name", "phone"]
    assert r2.facts["missing"] == ["phone"] and r2.slots["patient_name"] == "Priya Sharma"
    assert r3.action == Action.CONFIRM_BOOKING and r3.facts["phone"] == "******3210"
    assert "Priya Sharma" in r3.reply and "9876543210" not in r3.reply
    assert r4.action == Action.BOOKING_CONFIRMED and r4.facts["patient_name"] == "Priya Sharma"
    booking = new_dm.get_state("s1").bookings[0]
    assert booking.phone == "9876543210"


def test_full_name_during_alternatives_is_the_patient_not_a_doctor(new_dm):
    r1, r2, r3 = run(new_dm, "book Dr Rao on Friday at 10am", "Priya Sharma", "the second one")
    assert r1.action == Action.OFFER_ALTERNATIVES
    assert r2.action == Action.OFFER_ALTERNATIVES and r2.slots["doctor"] == "Dr. Anita Rao"
    assert r2.slots["patient_name"] == "Priya Sharma"
    assert any(n.startswith("ignored_doctor:") for n in r2.notes)
    assert r3.slots["doctor"] == "Dr. Anita Rao" and r3.facts["missing"] == ["phone"]


def test_first_name_alone_still_picks_the_doctor(new_dm):
    r1, r2 = run(new_dm, "book for anita", "book with priya on friday at 11am", sid="p2")
    assert r1.slots["doctor"] == "Dr. Anita Rao"
    assert r2.slots["doctor"] == "Dr. Priya Nair"


def test_patient_surname_shared_with_a_doctor_keeps_the_doctor(new_dm):
    r1, r2 = run(new_dm, "book Dr Rao on Friday at 10am", "Rahul Verma")
    assert r2.action == Action.OFFER_ALTERNATIVES and r2.slots["doctor"] == "Dr. Anita Rao"
    assert r2.slots["patient_name"] == "Rahul Verma"


def test_doctor_full_name_still_changes_the_doctor(new_dm):
    *_, r = run(new_dm, "book Dr Rao on Friday at 10am", "Rohan Verma")
    assert r.slots["doctor"] == "Dr. Rohan Verma"


def test_booking_after_a_single_doctor_answer_uses_that_doctor(dm):
    r1, r2 = run(dm, "which doctors are there for cardiology", "book on wednesday at 3pm")
    assert r1.action == Action.ANSWER_DIRECTORY
    assert r2.slots["doctor"] == "Dr. Anita Rao" and r2.slots["time"] == "15:00"


def test_booking_after_a_multi_doctor_answer_still_asks_for_the_doctor(dm):
    _, r = run(dm, "list all doctors", "book on wednesday at 3pm")
    assert r.action == Action.ASK_MISSING_SLOT and r.slots["doctor"] is None


def test_ordinal_picks_an_alternative_even_when_labelled_a_booking(dm):
    from clinic_assistant.schemas import ParseResult, Slots
    dm.handle("book Dr Rao on Friday at 10am", session_id="s1")
    state = dm.get_state("s1")
    parse = ParseResult(intent=Intent.BOOK_APPOINTMENT, confidence=0.9, slots=Slots(),
                        raw_text="the second one")
    d = dm.policy.decide(state, parse, TODAY, "the second one")
    assert "chose_alternative:2" in d.notes


def test_unavailable_slot_is_reported_before_asking_personal_details(new_dm):
    r = new_dm.handle("book Dr Rao on Friday at 10am", session_id="s1")
    assert r.action == Action.OFFER_ALTERNATIVES


def test_name_and_phone_in_one_message(new_dm):
    *_, r = run(new_dm, "book Dr Rao on Wednesday at 3pm", "Priya Sharma, 9876543210")
    assert r.action == Action.CONFIRM_BOOKING and r.slots["patient_name"] == "Priya Sharma"


@pytest.mark.parametrize("bad", ["12345", "98765 4321", "1234567890"])
def test_negative_invalid_phone_rejected(new_dm, bad):
    *_, r = run(new_dm, "book Dr Rao on Wednesday at 3pm", "Priya Sharma", bad)
    assert r.action == Action.INVALID_INPUT and r.facts["problem"] == "invalid_phone"
    assert r.pending_action == "awaiting_slot:phone"


def test_negative_invalid_name_rejected(new_dm):
    *_, r = run(new_dm, "book Dr Rao on Wednesday at 3pm", "123")
    assert r.action == Action.INVALID_INPUT and r.facts["problem"] == "invalid_name"


def test_doctor_change_while_asking_name_is_not_taken_as_name(new_dm):
    *_, r = run(new_dm, "book Dr Rao on Wednesday at 3pm", "Dr Nair")
    assert r.slots["doctor"] == "Dr. Priya Nair" and r.slots.get("patient_name") is None


def test_phone_correction_at_readback(dm):
    _, r = run(dm, "book Dr Rao on Wednesday at 3pm", "actually my number is 9123456789")
    assert r.action == Action.CORRECTION_APPLIED and r.facts["changed"] == {"phone": "******6789"}


def test_patient_details_kept_for_next_booking(new_dm):
    *_, r = run(new_dm, "book Dr Rao on Wednesday at 3pm", "Priya Sharma", "9876543210", "yes",
                "book Dr Nair on Friday at 11am")
    assert r.action == Action.CONFIRM_BOOKING and r.facts["patient_name"] == "Priya Sharma"


def test_redacted_state_masks_phone(dm):
    dm.handle("book Dr Rao on Wednesday at 3pm", session_id="s1")
    assert dm.get_state("s1").redacted()["slots"]["phone"] == "******3210"


BOOK_WED = ("book Dr Rao on Wednesday at 3pm", "yes")
BOOK_FRI = ("book Dr Nair on Friday at 11am", "yes")


def test_cancel_booking_asks_confirmation_then_frees_slot(dm, settings):
    *_, ask, done = run(dm, *BOOK_WED, "cancel my appointment", "yes")
    assert ask.action == Action.CONFIRM_CANCEL and ask.facts["booking"]["booking_id"] == "CC-1001"
    assert done.action == Action.BOOKING_CANCELLED and "CC-1001" in done.reply
    assert dm.get_state("s1").bookings[0].status == "cancelled"
    assert done.phase == Phase.IDLE.value
    again = dm.handle("book Dr Rao on Wednesday at 3pm", session_id="default")
    assert again.action == Action.CONFIRM_BOOKING             # the slot is free again


def test_cancel_declined_keeps_booking(dm):
    *_, r = run(dm, *BOOK_WED, "cancel my appointment", "no")
    assert r.action == Action.CANCEL_ABORTED
    assert dm.get_state("s1").bookings[0].status == "confirmed"
    assert r.phase == Phase.BOOKED.value


def test_cancel_with_several_bookings_asks_which(dm):
    *_, which, ask, done = run(dm, *BOOK_WED, *BOOK_FRI, "cancel my appointment",
                               "the second one", "yes")
    assert which.action == Action.CHOOSE_BOOKING and len(which.facts["bookings"]) == 2
    assert ask.facts["booking"]["doctor"] == "Dr. Priya Nair"
    assert done.action == Action.BOOKING_CANCELLED
    assert [b.status for b in dm.get_state("s1").bookings] == ["confirmed", "cancelled"]


@pytest.mark.parametrize("request_text, ref", [
    ("cancel CC-1001", "CC-1001"),
    ("please cancel my appointment on wednesday", "CC-1001"),
    ("I want to cancel my appointment with Dr Nair", "CC-1002"),
])
def test_cancel_picks_booking_by_reference_date_or_doctor(dm, request_text, ref):
    *_, r = run(dm, *BOOK_WED, *BOOK_FRI, request_text)
    assert r.action == Action.CONFIRM_CANCEL and r.facts["booking"]["booking_id"] == ref


def test_negative_cancel_with_no_bookings(dm):
    r = dm.handle("cancel my booking", session_id="s1")
    assert r.action == Action.NO_BOOKING


def test_negative_cancel_unknown_reference(dm):
    *_, r = run(dm, *BOOK_WED, "cancel CC-9999")
    assert r.action == Action.NO_BOOKING


def test_cancel_already_cancelled_booking_finds_nothing(dm):
    *_, r = run(dm, *BOOK_WED, "cancel my appointment", "yes", "cancel CC-1001")
    assert r.action == Action.NO_BOOKING


@pytest.mark.parametrize("stop", ["never mind", "cancel", "stop", "forget it"])
def test_abandon_booking_in_progress(dm, stop):
    _, r = run(dm, "book Dr Rao on Wednesday", stop)
    assert r.action == Action.FLOW_ABANDONED and "Nothing was booked" in r.reply
    assert r.phase == Phase.IDLE.value and r.slots["doctor"] is None
    assert dm.get_state("s1").bookings == []


def test_abandon_reschedule_keeps_existing_booking(dm):
    *_, r = run(dm, *BOOK_WED, "actually make it 11am", "stop")
    assert r.action == Action.FLOW_ABANDONED and r.facts["rescheduling"] is True
    booking = dm.get_state("s1").active_booking()
    assert booking.time == "15:00" and r.phase == Phase.BOOKED.value


def test_other_message_during_cancel_confirmation_leaves_cancel_mode(dm):
    *_, r = run(dm, *BOOK_WED, "cancel my appointment", "what are your hours on Saturday")
    assert r.action == Action.ANSWER_HOURS and r.phase == Phase.BOOKED.value
    assert dm.get_state("s1").bookings[0].status == "confirmed"


def test_emergency_during_cancel_confirmation(dm):
    *_, r = run(dm, *BOOK_WED, "cancel my appointment", "I have chest pain")
    assert r.action == Action.EMERGENCY_REDIRECT
    assert dm.get_state("s1").bookings[0].status == "confirmed"
    assert r.phase == Phase.BOOKED.value
