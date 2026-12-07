"""Entity gazetteer: maps free-text mentions to canonical directory entries.

"heart doctor" -> Cardiology, "dr rao" -> "Dr. Anita Rao", "ekg" -> ECG.
Built from the clinic directory JSON (Member 3 owns that data), so adding a doctor
there automatically teaches the NLU about them.
"""
from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


def _word_in(alias: str, text: str) -> bool:
    return re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", text) is not None


@dataclass
class DoctorMatch:
    canonical: Optional[str]   # directory name, or None if not found
    mention: Optional[str]     # what the user wrote ("rau"), even if unknown
    specialty: Optional[str] = None


class Gazetteer:
    def __init__(self, directory: dict):
        self.doctors: dict[str, str] = {}          # canonical name -> specialty
        self._doctor_alias: dict[str, str] = {}    # alias -> canonical name
        for d in directory.get("doctors", []):
            name = d["name"]
            self.doctors[name] = d["specialty"]
            bare = re.sub(r"^dr\.?\s+", "", name, flags=re.IGNORECASE).lower()  # "anita rao"
            parts = bare.split()
            for alias in {bare, *parts}:
                if len(alias) >= 3:
                    self._doctor_alias[alias] = name

        self.specialties: dict[str, str] = {}      # alias -> canonical
        for s in directory.get("specialties", []):
            self.specialties[s["name"].lower()] = s["name"]
            for syn in s.get("synonyms", []):
                self.specialties[syn.lower()] = s["name"]

        self.services: dict[str, str] = {}
        for s in directory.get("services", []):
            self.services[s["name"].lower()] = s["name"]
            for syn in s.get("synonyms", []):
                self.services[syn.lower()] = s["name"]

    @classmethod
    def from_file(cls, path: Path) -> "Gazetteer":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    # -- lookups ---------------------------------------------------------
    def find_doctor(self, lower_text: str) -> DoctorMatch:
        """Find a doctor mention. Handles typos ('mehtaa') and unknown names ('dr smith')."""
        # Longest alias first so "anita rao" wins over "rao".
        for alias in sorted(self._doctor_alias, key=len, reverse=True):
            if _word_in(alias, lower_text):
                name = self._doctor_alias[alias]
                return DoctorMatch(name, alias, self.doctors[name])

        # "dr <word>" that matched nothing: try fuzzy, else report as unknown.
        m = re.search(r"\bdr\.?\s+([a-z]+)", lower_text)
        if m:
            word = m.group(1)
            close = difflib.get_close_matches(word, list(self._doctor_alias), n=1, cutoff=0.8)
            if close:
                name = self._doctor_alias[close[0]]
                return DoctorMatch(name, word, self.doctors[name])
            return DoctorMatch(None, word)
        return DoctorMatch(None, None)

    def find_specialty(self, lower_text: str) -> Optional[str]:
        for alias in sorted(self.specialties, key=len, reverse=True):
            if _word_in(alias, lower_text):
                return self.specialties[alias]
        return None

    def find_service(self, lower_text: str) -> Optional[str]:
        for alias in sorted(self.services, key=len, reverse=True):
            if _word_in(alias, lower_text):
                return self.services[alias]
        return None

    # -- canonicalisation (used by validate.py on LLM output) -------------
    def canonical_doctor(self, value: str) -> Optional[str]:
        return self.find_doctor(value.lower()).canonical or (
            value if value in self.doctors else None
        )

    def canonical_specialty(self, value: str) -> Optional[str]:
        return self.find_specialty(value.lower())

    def canonical_service(self, value: str) -> Optional[str]:
        return self.find_service(value.lower())
