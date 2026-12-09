"""Keyword retrieval over the directory and FAQ; every hit carries its source for citation."""
from __future__ import annotations

import re
from typing import Any

from clinic_assistant.backend.directory import Directory

_STOP = {"a", "an", "the", "is", "are", "do", "does", "you", "your", "i", "my", "me", "of",
         "to", "for", "in", "on", "at", "what", "which", "who", "how", "can", "and", "or", "have"}


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP}


def build_index(directory: Directory) -> list[dict[str, Any]]:
    """One passage per doctor, service, opening-hours line and FAQ entry."""
    src = directory.path.name
    docs: list[dict[str, Any]] = []
    for i, d in enumerate(directory.doctors.values()):
        docs.append({"text": f"{d['name']} ({d['specialty']}) works on "
                             f"{', '.join(day.title() for day in d['days'])}.",
                     "source": f"{src}#doctors[{i}]"})
    for i, s in enumerate(directory.services):
        docs.append({"text": f"Service: {s['name']} (also called {', '.join(s.get('synonyms', []))}).",
                     "source": f"{src}#services[{i}]"})
    hours = directory.clinic.get("hours") or {}
    docs.append({"text": "Opening hours: " + "; ".join(
        f"{day.title()} {h or 'closed'}" for day, h in hours.items()),
        "source": f"{src}#clinic.hours"})
    for i, f in enumerate(directory.faq):
        docs.append({"text": f"{f['q']} {f['a']}", "answer": f["a"], "source": f"{src}#faq[{i}]"})
    for doc in docs:
        doc["_tokens"] = _tokens(doc["text"])
    return docs


def search(index: list[dict[str, Any]], query: str, k: int = 3) -> list[dict[str, Any]]:
    """Top-k passages by word overlap with the query; [] when nothing overlaps."""
    q = _tokens(query)
    scored = [(len(q & d["_tokens"]) / (len(q) or 1), d) for d in index]
    hits = sorted((s for s in scored if s[0] > 0), key=lambda s: -s[0])[:k]
    return [{"text": d.get("answer", d["text"]), "source": d["source"], "score": round(s, 2)}
            for s, d in hits]
