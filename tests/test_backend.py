"""Backend tests (Member 3): directory, availability, SQLite booking, validation, retrieval.

TODAY is Monday 2026-12-07: Tue 12-08, Wed 12-09, Fri 12-11, Sat 12-12, Sun 12-13.
"""
from __future__ import annotations

import pytest

from clinic_assistant.backend import ClinicDB, InvalidRequest
from clinic_assistant.dialogue import DialogueManager
from clinic_assistant.dialogue.backend import SlotTaken
from clinic_assistant.llm.render import Responder
from clinic_assistant.nlu.hybrid import NLUEngine
from clinic_assistant.schemas import Action
from tests.conftest import TODAY

RAO = "Dr. Anita Rao"


@pytest.fixture
def db(settings) -> ClinicDB:
    return ClinicDB(settings.directory_path, today=TODAY)


# -- directory -----------------------------------------------------------
def test_directory_lookups(db):
    assert db.clinic_name() == "CityCare Clinic"
    assert db.specialty_of(RAO) == "Cardiology"
    assert db.specialty_of("Dr. Smith") is None
    names = [e["name"] for e in db.directory(specialty="Dermatology")]
    assert names == ["Dr. Vikram Mehta", "Dr. Meera Krishnan"]
    assert "Physiotherapy" in db.services() and len(db.services()) == 7
    assert db.directory(service="ECG") == [{"service": "ECG"}]
    assert db.directory(service="MRI") == []
    assert db.directory(doctor="Dr. Smith") == []


def test_hours(db):
    assert db.hours("monday") == "09:00-17:00"
    assert db.hours("saturday") == "09:00-13:00"
    assert db.hours("sunday") is None


# -- availability --------------------------------------------------------
def test_free_slot_is_available(db):
    a = db.check(RAO, None, "2026-12-09", "15:00")
    assert a.available and a.doctor == RAO and a.specialty == "Cardiology"


def test_seeded_busy_slot_offers_alternatives(db):
    a = db.check(RAO, None, "2026-12-11", "10:00")
    assert not a.available and a.reason == "already_booked"
    assert a.alternatives[0] == {"doctor": RAO, "date": "2026-12-11", "time": "09:30"}
    assert len(a.alternatives) == 3
    assert all(alt["time"] not in ("10:00", "10:30") or alt["date"] != "2026-12-11"
               for alt in a.alternatives)


def test_any_doctor_of_specialty(db):
    a = db.check(None, "Dermatology", "2026-12-09", "11:00")
    assert a.available and a.doctor == "Dr. Meera Krishnan"


@pytest.mark.parametrize("date, time, reason", [
    ("2026-12-13", "10:00", "clinic_closed"),        # Sunday
    ("2026-12-12", "14:00", "outside_hours"),        # Saturday closes 13:00
    ("2026-12-09", "16:45", "outside_hours"),        # not on the 30-minute grid
    ("2026-12-08", "10:00", "doctor_not_working"),   # Rao does not work Tuesdays
])
def test_unavailable_reasons(db, date, time, reason):
    assert db.check(RAO, None, date, time).reason == reason


def test_unknown_doctor_or_specialty(db):
    assert db.check("Dr. Smith", None, "2026-12-09", "10:00").reason == "no_doctor_for_specialty"
    assert db.check(None, "Neurology", "2026-12-09", "10:00").reason == "no_doctor_for_specialty"


# -- booking -------------------------------------------------------------
def test_book_then_slot_is_taken(db):
    ref = db.book(RAO, "2026-12-09", "15:00", "s1", patient_name="Test", phone="9876543210")
    assert ref == "CC-1001"
    a = db.check(RAO, None, "2026-12-09", "15:00")
    assert a.reason == "already_booked" and a.alternatives


def test_double_booking_raises(db):
    db.book(RAO, "2026-12-09", "15:00", "s1")
    with pytest.raises(SlotTaken):
        db.book(RAO, "2026-12-09", "15:00", "s2")


def test_cancel_releases_slot(db):
    ref = db.book(RAO, "2026-12-09", "15:00", "s1")
    assert db.cancel(ref) is True
    assert db.check(RAO, None, "2026-12-09", "15:00").available
    assert db.cancel(ref) is False
    assert db.cancel("CC-9999") is False
    assert db.cancel("DROP TABLE bookings") is False


def test_bookings_persist_across_restart(settings, tmp_path):
    path = tmp_path / "bookings.db"
    ref = ClinicDB(settings.directory_path, path, today=TODAY).book(
        RAO, "2026-12-09", "15:00", "s1", phone="9876543210")
    reopened = ClinicDB(settings.directory_path, path, today=TODAY)
    assert reopened.check(RAO, None, "2026-12-09", "15:00").reason == "already_booked"
    [b] = reopened.bookings("s1")
    assert b["booking_id"] == ref and b["phone"] == "******3210"
    assert reopened.cancel(ref)


# -- input safety --------------------------------------------------------
@pytest.mark.parametrize("kwargs", [
    {"doctor": "Dr. Smith"},
    {"date": "2026-12-01"},          # past
    {"date": "2026-13-40"},
    {"time": "25:00"},
    {"time": "10:15"},
    {"phone": "12345"},
])
def test_book_rejects_bad_input(db, kwargs):
    args = {"doctor": RAO, "date": "2026-12-09", "time": "15:00", "phone": None, **kwargs}
    with pytest.raises(InvalidRequest):
        db.book(args["doctor"], args["date"], args["time"], "s1", phone=args["phone"])


def test_check_rejects_past_or_malformed(db):
    with pytest.raises(InvalidRequest):
        db.check(RAO, None, "2026-12-01", "10:00")
    with pytest.raises(InvalidRequest):
        db.check(RAO, None, "next week", "10:00")
    with pytest.raises(InvalidRequest):
        db.check(RAO, None, "2026-12-09", "3pm")


# -- retrieval -----------------------------------------------------------
def test_search_cites_source(db):
    [top, *_] = db.search("is there parking")
    assert "parking" in top["text"].lower() and top["source"].startswith("clinic_directory.json#faq")
    assert db.search("xyzzy") == []


# -- end to end through the dialogue manager -----------------------------
def test_dialogue_books_through_real_backend(settings, tmp_path):
    db = ClinicDB(settings.directory_path, tmp_path / "b.db", today=TODAY)
    dm = DialogueManager(nlu=NLUEngine(settings, client=None, mode="rules"),
                         responder=Responder(settings, client=None),
                         backend=db, settings=settings, today=TODAY)
    for text in ["book Dr Rao on Wednesday at 3pm", "Test Patient", "9876543210"]:
        r = dm.handle(text, session_id="e2e")
        if r.action == Action.CONFIRM_BOOKING:
            break
    assert r.action == Action.CONFIRM_BOOKING
    r = dm.handle("yes", session_id="e2e")
    assert r.action == Action.BOOKING_CONFIRMED
    assert db.bookings("e2e")[0]["booking_id"] == r.facts["booking_id"]
