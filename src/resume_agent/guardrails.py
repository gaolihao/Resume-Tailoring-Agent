"""Checks on the tailored resume that do not depend on an LLM.

They catch the most damaging kinds of invention: numbers, skills, and employers
that never appear in the source resume. They are word-based, so they can miss a
subtle exaggeration; the LLM review and the user still have to read the result.
"""

from __future__ import annotations

import re

from resume_agent.models import JobAnalysis, TailoredResume
from resume_agent.textmatch import match_terms, specific, stems, words

_NUMBER = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s?([kmb](?![a-z]))?", re.IGNORECASE)
_SCALE = {"k": 1e3, "m": 1e6, "b": 1e9}
_NUMBER_WORDS = {
    word: float(value)
    for value, word in enumerate(
        "one two three four five six seven eight nine ten eleven twelve".split(), start=1
    )
}


def _numbers(text: str) -> set[float]:
    found = set()
    for digits, scale in _NUMBER.findall(text):
        found.add(float(digits.replace(",", "")) * _SCALE.get(scale.lower(), 1))
    return found


def _source_numbers(text: str) -> set[float]:
    spelled = {_NUMBER_WORDS[w] for w in re.findall(r"[a-z]+", text.lower()) if w in _NUMBER_WORDS}
    return _numbers(text) | spelled


def _skill_parts(entry: str) -> list[str]:
    """Split 'Languages: Python, Go' into ['Python', 'Go']."""
    return [part.strip() for part in re.split(r"[,;|()/]", entry.split(":", 1)[-1]) if part.strip()]


def _sections(tailored: TailoredResume) -> list[tuple[str, str]]:
    sections = [("Summary", tailored.professional_summary)]
    for entry in tailored.experience_entries:
        role = entry.role_lines[0] if entry.role_lines else "Experience"
        sections.extend((role, text) for text in [*entry.role_lines, *entry.bullets])
    sections.extend(("Skills", text) for text in tailored.skills_section)
    sections.extend(("Education", text) for text in tailored.education)
    sections.extend(("Projects", text) for text in tailored.projects)
    sections.extend(("Additional", text) for text in tailored.additional_sections)
    return sections


def find_unsupported_claims(
    resume_text: str,
    tailored: TailoredResume,
    job: JobAnalysis | None = None,
) -> list[str]:
    """List claims in the tailored resume that the source resume does not back up."""
    source = stems(resume_text)
    numbers = _source_numbers(resume_text)
    issues: list[str] = []

    for label, text in _sections(tailored):
        for number in sorted(_numbers(text) - numbers):
            issues.append(f"{label}: the number {number:,g} is not in the original resume.")

    for entry in tailored.skills_section:
        for part in _skill_parts(entry):
            named = specific(part)
            if named and match_terms(named, source)[1] < 0.6:
                issues.append(f"Skills: “{part}” is not in the original resume.")

    for entry in tailored.experience_entries:
        for line in entry.role_lines:
            if words(line) and match_terms(line, source)[1] < 0.75:
                issues.append(f"Experience: “{line}” does not match a role in the original resume.")

    if job:
        written = stems(" ".join(text for label, text in _sections(tailored) if label != "Skills"))
        for requirement in [*job.must_have_skills, *job.nice_to_have_skills]:
            for part in _skill_parts(requirement):
                named = stems(specific(part))
                if named and named <= written and not named & source:
                    issues.append(f"“{part}” comes from the posting, not the original resume.")

    return list(dict.fromkeys(issues))


def keyword_coverage(job: JobAnalysis, text: str) -> tuple[int, int]:
    """Count how many of the posting's skills and keywords appear in the text."""
    terms = {
        term.strip().lower()
        for term in [*job.must_have_skills, *job.nice_to_have_skills, *job.keywords]
        if words(term)
    }
    source = stems(text)
    covered = sum(match_terms(specific(term) or term, source)[1] >= 0.6 for term in terms)
    return covered, len(terms)
