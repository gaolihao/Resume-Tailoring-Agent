"""Small, deterministic word matching shared by the evidence and truth checks."""

from __future__ import annotations

import re

_STOP = set(
    "a an the and or to of in on for with by is are be as at from that this it "
    "your you our we using use".split()
)

_ALIASES = {
    "postgres": "postgresql",
    "js": "javascript",
    "ts": "typescript",
    "k8s": "kubernetes",
    "golang": "go",
}

_SUFFIXES = ("ations", "ation", "ments", "ment", "ings", "ing", "ful", "ed", "es", "s", "e")

# Single letters that are real skills. Other single letters are noise.
_ONE_LETTER = {"c", "r"}


def stem(word: str) -> str:
    """Map simple variants together (APIs/API, RESTful/REST, mentored/mentoring)."""
    word = _ALIASES.get(word, word)
    if not word.isalpha():
        return word
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def words(text: str) -> list[str]:
    """Lowercase words, keeping names such as C++, C#, Node.js and .NET readable."""
    found = re.findall(r"[a-z0-9][a-z0-9+#.]*", text.lower())
    cleaned = (word.rstrip(".") for word in found)
    return [
        word
        for word in cleaned
        if word not in _STOP and (len(word) > 1 or word in _ONE_LETTER or word.isdigit())
    ]


def stems(text: str) -> set[str]:
    return {stem(word) for word in words(text)}


def match_terms(claim: str, source_stems: set[str]) -> tuple[list[str], float]:
    """Return the claim's words found in the source, and the share that was found."""
    claim_words = list(dict.fromkeys(words(claim)))
    if not claim_words:
        return [], 0.0
    matched = [word for word in claim_words if stem(word) in source_stems]
    return matched, len(matched) / len(claim_words)


# Words that describe a skill rather than name one.
_GENERIC = {
    stem(word)
    for word in (
        "ability application applications best code design development engineering "
        "environment environments experience familiarity framework frameworks knowledge "
        "language languages pipeline pipelines practices production proficiency "
        "programming service services skills software solid strong system systems "
        "technologies tool tools understanding work working years"
    ).split()
}


def specific(text: str) -> str:
    """Drop generic words, so 'Docker production experience' is judged on Docker."""
    return " ".join(word for word in words(text) if stem(word) not in _GENERIC)
