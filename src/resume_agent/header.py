"""Copy the name and contact lines straight from the source resume.

The LLM never rewrites these, so they cannot be dropped or changed.
"""

from __future__ import annotations

import re

from resume_agent.structure import detect_section

_MAX_LINES = 10
_CONTACT = re.compile(
    r"@|https?://|www\.|linkedin|github|\.(?:com|dev|io|me)\b"
    r"|\+?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}"
    ,
    re.IGNORECASE,
)
_LOCATION = re.compile(r"^(?:[A-Z][A-Za-z.'-]*\s?)+,\s*(?:[A-Z][A-Za-z.]*\s?)+$")


def _is_contact(line: str) -> bool:
    return len(line) <= 160 and bool(_CONTACT.search(line) or _LOCATION.match(line))


def extract_header(resume_text: str) -> list[str]:
    """Return the name plus contact lines found above the first section heading."""
    lines = [line.strip() for line in resume_text.splitlines() if line.strip()]
    top: list[str] = []
    for line in lines[:_MAX_LINES]:
        if detect_section(line.lstrip("# ")):
            break
        top.append(line.lstrip("# "))
    if not top:
        return []

    contact = [i for i, line in enumerate(top) if _is_contact(line)]
    last = contact[-1] if contact else 0
    # Short lines between the name and the last contact line are usually a job title.
    return [
        line
        for i, line in enumerate(top[: last + 1])
        if i == 0 or i in contact or len(line) <= 60
    ]
