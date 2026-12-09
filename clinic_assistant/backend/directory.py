"""Read-only clinic directory: doctors, specialties, services, hours and FAQ from the JSON file."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional


class Directory:
    """Lookups over `data/clinic_directory.json`. Names returned are always canonical."""

    def __init__(self, path: Path):
        self.path = Path(path)
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.clinic: dict[str, Any] = data.get("clinic", {})
        self.doctors: dict[str, dict[str, Any]] = {d["name"]: d for d in data.get("doctors", [])}
        self.specialties: list[dict[str, Any]] = data.get("specialties", [])
        self.services: list[dict[str, Any]] = data.get("services", [])
        self.faq: list[dict[str, Any]] = data.get("faq", [])
        self.seed_busy: set[tuple[str, str, str]] = {
            (b["doctor"], b["weekday"], b["time"]) for b in data.get("seed_busy", [])
        }

    def clinic_name(self) -> str:
        return self.clinic.get("name", "our clinic")

    def specialty_of(self, doctor: str) -> Optional[str]:
        d = self.doctors.get(doctor)
        return d["specialty"] if d else None

    def works_on(self, doctor: str, weekday: str) -> bool:
        return weekday in self.doctors[doctor]["days"]

    def doctors_in(self, specialty: Optional[str]) -> list[str]:
        return [n for n, d in self.doctors.items() if d["specialty"] == specialty]

    def hours(self, weekday: str) -> Optional[str]:
        """'HH:MM-HH:MM' for the weekday, or None when closed."""
        return (self.clinic.get("hours") or {}).get((weekday or "").lower())

    def lookup(self, doctor=None, specialty=None, service=None) -> list[dict[str, Any]]:
        """[{name, specialty, days}] or [{service}]; [] when nothing matches."""
        if service:
            names = {s["name"] for s in self.services}
            return [{"service": service}] if service in names else []
        docs = list(self.doctors.values())
        if doctor:
            docs = [d for d in docs if d["name"] == doctor]
        elif specialty:
            docs = [d for d in docs if d["specialty"] == specialty]
        return [{"name": d["name"], "specialty": d["specialty"], "days": list(d["days"])}
                for d in docs]
