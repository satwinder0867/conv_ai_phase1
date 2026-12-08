"""Deterministic reply templates: the safety net under the LLM renderer.

Used when (a) the action is safety-critical, (b) the LLM is off/unavailable, or
(c) the LLM's reply failed the grounding check. They only use values in `facts`,
so they are correct by construction - just less natural.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Any

from clinic_assistant.config import Settings
from clinic_assistant.schemas import Action

_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_HHMM = re.compile(r"^\d{2}:\d{2}$")


def fmt_date(iso: str) -> str:
    """'2026-12-11' -> 'Friday, 11 December 2026'."""
    try:
        d = date.fromisoformat(iso)
    except ValueError:
        return iso
    return f"{d.strftime('%A')}, {d.day} {d.strftime('%B %Y')}"


def fmt_time(hhmm: str) -> str:
    """'14:00' -> '2:00 PM'."""
    if not _HHMM.match(hhmm):
        return hhmm
    h, m = int(hhmm[:2]), hhmm[3:]
    return f"{(h % 12) or 12}:{m} {'PM' if h >= 12 else 'AM'}"


def build_display_map(facts: Any) -> dict[str, str]:
    """Map every ISO date / HH:MM string found in `facts` to a friendly form.

    Handed to the LLM so it copies "Friday, 11 December 2026" instead of
    inventing its own (possibly wrong) rendering.
    """
    out: dict[str, str] = {}

    def walk(v: Any) -> None:
        if isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)
        elif isinstance(v, str):
            if _ISO.match(v):
                out[v] = fmt_date(v)
            elif _HHMM.match(v):
                out[v] = fmt_time(v)

    walk(facts)
    return out


def _slot_text(f: dict) -> str:
    parts = []
    if f.get("doctor"):
        parts.append(f["doctor"])
    elif f.get("specialty"):
        parts.append(f"a {f['specialty']} doctor")
    if f.get("date"):
        parts.append(f"on {fmt_date(f['date'])}")
    if f.get("time"):
        parts.append(f"at {fmt_time(f['time'])}")
    return " ".join(parts)


_QUESTION = {
    "doctor": "Which doctor or specialty would you like to see?",
    "specialty": "Which specialty would you like to see?",
    "date": "What date works for you?",
    "time": "What time would you prefer?",
    "service": "Which service do you need?",
    "patient_name": "May I have the patient's full name?",
    "phone": "What is the best contact number? (10-digit mobile)",
}


def _patient_text(f: dict) -> str:
    """', for Ravi Kumar (mobile ******3210)' when patient details are present."""
    if not f.get("patient_name"):
        return ""
    phone = f" (mobile {f['phone']})" if f.get("phone") else ""
    return f", for {f['patient_name']}{phone}"


def _booking_text(b: dict) -> str:
    """'Dr. Anita Rao on Friday, 11 December 2026 at 9:30 AM (ref CC-1001)'."""
    ref = f" (ref {b['booking_id']})" if b.get("booking_id") else ""
    return _slot_text(b) + ref


def render_template(action: Action, facts: dict, settings: Settings) -> str:
    f = facts or {}

    if action == Action.GREET:
        clinic = f.get("clinic_name", "our clinic")
        return (f"Hello! Welcome to {clinic}. I can tell you about our doctors, services and "
                "opening hours, and help you book an appointment. How can I help?")

    if action == Action.ANSWER_DIRECTORY:
        entries = f.get("entries") or []
        if f.get("not_found") or not entries:
            return ("I couldn't find that in our directory. You can ask about our doctors, "
                    "specialties or services.")
        lines = []
        for e in entries:
            line = e.get("name") or e.get("service") or "Entry"
            if e.get("specialty"):
                line += f" ({e['specialty']})"
            if e.get("days"):
                line += f", available {', '.join(x.capitalize() for x in e['days'])}"
            lines.append(line)
        return "Here is what I found: " + "; ".join(lines) + "."

    if action == Action.ANSWER_HOURS:
        day = (f.get("weekday") or "").capitalize()
        if f.get("closed"):
            return f"We are closed on {day}s." if day else "We are closed that day."
        if f.get("hours"):
            hrs = f["hours"].replace("-", " to ")
            return f"On {day or 'that day'}, we are open from {hrs}."
        return "I don't have the opening hours for that day."

    if action == Action.ASK_MISSING_SLOT:
        have = _slot_text(f.get("have") or {})
        missing = f.get("missing") or []
        q = _QUESTION.get(missing[0], "Could you give me a bit more detail?") if missing else \
            "Could you give me a bit more detail?"
        return f"Got it, {have}. {q}" if have else q

    if action == Action.CONFIRM_BOOKING:
        return f"Please confirm: {_slot_text(f)}{_patient_text(f)}. Shall I book it? (yes/no)"

    if action == Action.BOOKING_CONFIRMED:
        ref = f" Your booking reference is {f['booking_id']}." if f.get("booking_id") else ""
        return f"Your appointment is booked: {_slot_text(f)}{_patient_text(f)}.{ref}"

    if action in (Action.OFFER_ALTERNATIVES, Action.SLOT_UNAVAILABLE):
        req = _slot_text(f.get("requested") or f)
        alts = f.get("alternatives") or []
        head = f"Sorry, {req} isn't available."
        if not alts:
            return head + " Would you like to try a different day or doctor?"
        opts = "; ".join(_slot_text(a) for a in alts)
        return f"{head} I can offer: {opts}. Which would you prefer?"

    if action == Action.CORRECTION_APPLIED:
        cur = f.get("current") or {}
        return f"Updated. Now: {_slot_text(cur)}{_patient_text(cur)}. Is that right?"

    if action == Action.SUGGEST_TIMES:
        have = _slot_text(f.get("have") or {})
        period = f.get("period") or ""
        label = "" if period == "anytime" else f" {period}"
        opts = "; ".join(fmt_time(o["time"]) + (f" with {o['doctor']}" if o.get("doctor") and
                         o.get("doctor") != (f.get("have") or {}).get("doctor") else "")
                         for o in f.get("options") or [])
        return f"Free{label} slots for {have}: {opts}. Which would you prefer?"

    if action == Action.CONFIRM_CANCEL:
        return f"Cancel your appointment: {_booking_text(f.get('booking') or {})}? (yes/no)"

    if action == Action.BOOKING_CANCELLED:
        return f"Your appointment is cancelled: {_booking_text(f.get('booking') or {})}."

    if action == Action.CANCEL_ABORTED:
        if not f.get("booking"):
            return "Okay, nothing was cancelled."
        return f"Okay, your appointment is still booked: {_booking_text(f['booking'])}."

    if action == Action.CHOOSE_BOOKING:
        opts = "; ".join(f"{i}) {_booking_text(b)}"
                         for i, b in enumerate(f.get("bookings") or [], start=1))
        return f"You have more than one appointment: {opts}. Which one should I cancel?"

    if action == Action.NO_BOOKING:
        return ("I couldn't find a matching appointment booked in this conversation. "
                "You can give the booking reference, like CC-1001.")

    if action == Action.FLOW_ABANDONED:
        if f.get("rescheduling"):
            return "Okay, I've stopped. Your existing appointment is unchanged."
        return "Okay, I've stopped. Nothing was booked. Is there anything else I can help with?"

    if action == Action.ASK_WHAT_TO_CHANGE:
        cur = _slot_text(f.get("current") or {})
        if f.get("rescheduling"):
            head = "No problem, your existing booking is unchanged."
        else:
            head = f"No problem, nothing is booked yet ({cur})." if cur else "No problem."
        return head + " What would you like to change: the doctor, the date or the time?"

    if action == Action.INVALID_INPUT:
        problem = str(f.get("problem", ""))
        detail = f.get("detail", "")
        if problem.startswith("date_in_past"):
            return "That date has already passed. Could you pick a date from today onwards?"
        if problem.startswith("unknown_doctor"):
            return (f"I couldn't find {detail or 'that doctor'} in our directory. "
                    "Could you check the name or tell me the specialty you need?")
        if problem.startswith("invalid_time"):
            return "I couldn't read that time. Could you give it like 10:30 AM?"
        if problem.startswith("invalid_name"):
            return "I couldn't read that as a name. Could you give the patient's full name?"
        if problem.startswith("invalid_phone"):
            return ("That doesn't look like a valid mobile number. "
                    "Could you give a 10-digit number, like 98765 43210?")
        if problem.startswith("invalid_date"):
            return "I couldn't read that date. Could you give it like 11 December?"
        return "I couldn't use that. Could you rephrase or check the details?"

    if action == Action.OUT_OF_SCOPE:
        return ("I can only help with our doctors, services, opening hours and appointments. "
                "I can't give medical advice - please speak to a doctor.")

    if action == Action.EMERGENCY_REDIRECT:
        number = f.get("emergency_number") or settings.emergency_number
        return (f"This may be an emergency. Please call {number} or go to the nearest "
                "emergency room right now. I can't help with urgent medical situations.")

    if action == Action.CLARIFY:
        return ("Sorry, I didn't quite catch that. Could you rephrase? I can help with "
                "doctors, opening hours, or booking an appointment.")

    return "Sorry, something went wrong on our side. Please try again in a moment."
