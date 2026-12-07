import pytest

from clinic_assistant.schemas import ConversationContext, Intent, ParseResult, Slots
from clinic_assistant.nlu.validate import validate
from datetime import date

TODAY = date(2026, 12, 7)


def parse(engine, ctx, text):
    return engine.parse(text, ctx)


@pytest.mark.parametrize("text,intent", [
    ("hello", Intent.GREETING),
    ("Which doctors do you have in cardiology?", Intent.ASK_DIRECTORY),
    ("What are your opening hours?", Intent.ASK_HOURS),
    ("Book me a dermatologist", Intent.BOOK_APPOINTMENT),
    ("I want to see a skin doctor", Intent.BOOK_APPOINTMENT),
    ("yes", Intent.CONFIRM),
    ("nope", Intent.DENY),
    ("what medicine should I take for fever", Intent.OUT_OF_SCOPE),
    ("tell me a joke", Intent.OUT_OF_SCOPE),
    ("I have chest pain", Intent.EMERGENCY),
])
def test_intents(rules_engine, ctx, text, intent):
    assert parse(rules_engine, ctx, text).intent == intent


def test_booking_slots(rules_engine, ctx):
    r = parse(rules_engine, ctx, "Book Dr. Rao tomorrow at 10:30am")
    assert r.intent == Intent.BOOK_APPOINTMENT
    assert r.slots.doctor == "Dr. Anita Rao"
    assert r.slots.date == "2026-12-08" and r.slots.time == "10:30"


def test_synonym_maps_to_specialty(rules_engine, ctx):
    assert parse(rules_engine, ctx, "book a heart doctor").slots.specialty == "Cardiology"


def test_correction_is_modify_with_new_date(rules_engine):
    ctx = ConversationContext(today="2026-12-07", pending_action="awaiting_confirmation")
    r = rules_engine.parse("Actually, make it Friday instead", ctx)
    assert r.intent == Intent.MODIFY_BOOKING and r.slots.date == "2026-12-11"


def test_context_follow_up_hours_weekday(rules_engine):
    ctx = ConversationContext(today="2026-12-07", last_intent=Intent.ASK_HOURS)
    r = rules_engine.parse("And on Saturdays?", ctx)
    assert r.intent == Intent.ASK_HOURS
    assert r.slots.weekday == "saturday" and r.slots.date is None


def test_slot_answer_during_booking(rules_engine):
    ctx = ConversationContext(today="2026-12-07", last_intent=Intent.BOOK_APPOINTMENT,
                              pending_action="awaiting_slot:date")
    r = rules_engine.parse("next friday at 4 pm", ctx)
    assert r.intent == Intent.BOOK_APPOINTMENT
    assert (r.slots.date, r.slots.time) == ("2026-12-11", "16:00")


def test_unknown_doctor_flagged_not_invented(rules_engine, ctx):
    r = parse(rules_engine, ctx, "Book an appointment with Dr. Smith tomorrow")
    assert r.slots.doctor is None
    assert "unknown_doctor:smith" in r.warnings


def test_typo_in_doctor_name_is_fuzzy_matched(rules_engine, ctx):
    assert parse(rules_engine, ctx, "book dr mehtaa friday").slots.doctor == "Dr. Vikram Mehta"


def test_past_date_flagged(rules_engine, ctx):
    r = parse(rules_engine, ctx, "book Dr. Rao on 2026-12-01")
    assert any(w.startswith("date_in_past") for w in r.warnings)


@pytest.mark.parametrize("text", ["", "   ", "asdfghjkl", "???"])
def test_empty_or_gibberish_asks_clarification(rules_engine, ctx, text):
    r = parse(rules_engine, ctx, text)
    assert r.intent == Intent.UNKNOWN and r.needs_clarification


def test_out_of_scope_carries_no_slots(rules_engine, ctx):
    r = parse(rules_engine, ctx, "What's the weather today?")
    assert r.intent == Intent.OUT_OF_SCOPE and r.slots.filled() == {}


def test_conflicting_intents_lower_confidence(rules_engine, ctx):
    r = parse(rules_engine, ctx, "Which doctors can I book an appointment with?")
    assert r.confidence < 0.85


# ---- validate() on hostile / sloppy (e.g. LLM) output -------------------
def test_validate_strips_hallucinations(gaz):
    r = ParseResult(intent=Intent.BOOK_APPOINTMENT, confidence=0.9, slots=Slots(
        doctor="Dr. Nobody", specialty="Astrology", date="2026-02-30", time="25:99", weekday="funday"))
    out = validate(r, gaz, TODAY)
    assert out.slots.filled() == {}
    assert len(out.warnings) == 5


def test_validate_flags_mismatch(gaz):
    r = ParseResult(slots=Slots(doctor="Dr. Anita Rao", specialty="Dermatology"))
    assert any(w.startswith("doctor_specialty_mismatch") for w in validate(r, gaz, TODAY).warnings)


def test_validate_canonicalises(gaz):
    r = ParseResult(slots=Slots(doctor="rao", specialty="heart", time="9:05"))
    s = validate(r, gaz, TODAY).slots
    assert (s.doctor, s.specialty, s.time) == ("Dr. Anita Rao", "Cardiology", "09:05")
