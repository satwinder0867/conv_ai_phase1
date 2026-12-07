"""Step 1 of the pipeline: clean the raw user text and reject unusable input.

Everything downstream works on `Preprocessed`, never on the raw string.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

MAX_CHARS = 500  # longer input is truncated (cost control + prompt-injection surface)

# Phrases that try to hijack the LLM. We do not block the turn (a real user could
# say them innocently); we flag it so the LLM prompt and the logs know.
_INJECTION = re.compile(
    r"ignore (all |any |the )?(previous|prior|above) (instructions|prompts?)"
    r"|disregard (the )?(system|previous) (prompt|instructions)"
    r"|you are now\b|reveal (your|the) (system )?prompt",
    re.IGNORECASE,
)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass
class Preprocessed:
    original: str                    # exactly what the user typed
    clean: str                       # normalised, original casing
    lower: str                       # lowercase copy used for matching
    tokens: list[str] = field(default_factory=list)
    is_empty: bool = False
    is_gibberish: bool = False
    truncated: bool = False
    suspicious: bool = False         # looks like prompt injection

    @property
    def usable(self) -> bool:
        return not (self.is_empty or self.is_gibberish)


def normalize(text: str) -> str:
    """Unicode-normalise, drop control characters, standardise a few spellings.

    * NFKC turns full-width/curly characters into plain ones.
    * "a.m."/"p.m." become "am"/"pm" so the time parser only needs one form.
    * Whitespace runs collapse to one space.
    """
    text = unicodedata.normalize("NFKC", text)
    text = _CONTROL.sub(" ", text)
    text = text.replace("’", "'").replace("‘", "'")
    text = re.sub(r"\b([ap])\.m\.?", r"\1m", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def looks_like_gibberish(text: str) -> bool:
    """Cheap heuristic: too few letters, or no vowel in a long 'word'.

    "asdfghjkl" and "!!!???" are rejected. Short real words ("hi", "ok", "no",
    "gp") pass because they are short or contain a vowel/known form.
    """
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return True
    if len(letters) / max(len(text.replace(" ", "")), 1) < 0.5:
        return True
    words = re.findall(r"[a-zA-Z]+", text)
    # No word has a vowel and the text is long enough to be a real attempt.
    if len(text) >= 5 and not any(re.search(r"[aeiouAEIOU]", w) for w in words):
        return True
    # A single long word with no vowel pattern variety (keyboard mashing).
    if len(words) == 1 and len(words[0]) >= 7 and not re.search(
        r"[aeiou].*[aeiou]", words[0], re.IGNORECASE
    ):
        return True
    return False


def preprocess(text: str | None) -> Preprocessed:
    original = text if isinstance(text, str) else ""
    clean = normalize(original)
    truncated = False
    if len(clean) > MAX_CHARS:
        clean = clean[:MAX_CHARS]
        truncated = True
    if not clean:
        return Preprocessed(original, "", "", [], is_empty=True)
    lower = clean.lower()
    tokens = re.findall(r"[a-z0-9]+(?:['\-][a-z0-9]+)*", lower)
    return Preprocessed(
        original=original,
        clean=clean,
        lower=lower,
        tokens=tokens,
        is_gibberish=looks_like_gibberish(clean),
        truncated=truncated,
        suspicious=bool(_INJECTION.search(clean)),
    )
