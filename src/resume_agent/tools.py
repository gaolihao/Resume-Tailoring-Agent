"""Research tools.

The tools are built per run and bound to the user's own resume and posting. The
model chooses when to call them, but it cannot choose a file path or a URL, so a
malicious job posting cannot make it read other files or reach other hosts.
"""

from __future__ import annotations

import html
import ipaddress
import json
import re
import socket
from functools import cached_property
from urllib.parse import urljoin, urlparse

import httpx
from langchain_core.tools import BaseTool, tool

from resume_agent.errors import JobSourceError
from resume_agent.parsers import extract_resume_text
from resume_agent.textmatch import match_terms, specific, stems

_USER_AGENT = "resume-tailoring-agent/0.2"
_MAX_REDIRECTS = 5
_MAX_DOWNLOAD_BYTES = 3_000_000
_MAX_JOB_CHARS = 20_000
_MIN_JOB_WORDS = 30
_PASTE_HINT = "Paste the job description text instead."


def is_url(value: str) -> bool:
    value = value.strip()
    parsed = urlparse(value)
    return (
        len(value.split()) == 1
        and parsed.scheme.lower() in {"http", "https"}
        and bool(parsed.netloc)
    )


class ResearchSources:
    """The one resume and one job posting that a run is allowed to read."""

    def __init__(self, resume_path: str, job_source: str) -> None:
        self.resume_path = resume_path
        self.job_source = job_source.strip()
        self.job_is_url = is_url(self.job_source)

    @cached_property
    def resume_text(self) -> str:
        return extract_resume_text(self.resume_path)

    @cached_property
    def job_text(self) -> str:
        if self.job_is_url:
            return fetch_job_posting(self.job_source)
        if len(self.job_source.split()) < _MIN_JOB_WORDS:
            raise JobSourceError(
                "That's too short to be a job description. Paste the full posting or a link to it."
            )
        return self.job_source[:_MAX_JOB_CHARS]


def build_research_tools(sources: ResearchSources) -> list[BaseTool]:
    @tool
    def parse_resume() -> str:
        """Read the candidate's resume and return it as plain text."""
        return sources.resume_text

    @tool
    def read_job_posting() -> str:
        """Read the job posting the candidate chose and return it as plain text."""
        try:
            return sources.job_text
        except JobSourceError as exc:
            return json.dumps({"error": str(exc)})

    @tool
    def evidence_check(claim: str) -> str:
        """Check whether one skill or requirement is backed up by wording in the resume."""
        return json.dumps(check_evidence(claim, sources.resume_text))

    return [parse_resume, read_job_posting, evidence_check]


def check_evidence(claim: str, resume_text: str) -> dict:
    """Word-overlap check (not another LLM): supported, partial, or unsupported."""
    matched, coverage = match_terms(specific(claim) or claim, stems(resume_text))
    if coverage >= 0.6:
        status = "supported"
    elif coverage >= 0.3:
        status = "partial"
    else:
        status = "unsupported"
    return {
        "claim": claim,
        "status": status,
        "matched_terms": matched[:20],
        "coverage": round(coverage, 3),
        "note": "Word overlap only. It does not prove the candidate did the work.",
    }


def fetch_job_posting(url: str) -> str:
    """Download a public job posting and return its text."""
    try:
        page = _download(url)
    except httpx.HTTPStatusError as exc:
        raise JobSourceError(
            f"The job site refused the request (HTTP {exc.response.status_code}). {_PASTE_HINT}"
        ) from exc
    except (httpx.HTTPError, httpx.InvalidURL, OSError) as exc:
        raise JobSourceError(f"I couldn't open that link. {_PASTE_HINT}") from exc

    text = job_text_from_html(page)
    if len(text.split()) < _MIN_JOB_WORDS:
        raise JobSourceError(
            f"That page has no readable job description, often because it needs JavaScript "
            f"or a login. {_PASTE_HINT}"
        )
    return text[:_MAX_JOB_CHARS]


def _download(url: str) -> str:
    with httpx.Client(timeout=20.0, headers={"User-Agent": _USER_AGENT}) as client:
        for _ in range(_MAX_REDIRECTS + 1):
            _require_public_host(url)
            with client.stream("GET", url) as response:
                if response.is_redirect:
                    url = urljoin(url, response.headers["location"])
                    continue
                response.raise_for_status()
                body = bytearray()
                for chunk in response.iter_bytes():
                    body.extend(chunk)
                    if len(body) > _MAX_DOWNLOAD_BYTES:
                        raise JobSourceError(f"That page is too large. {_PASTE_HINT}")
                return body.decode(response.encoding or "utf-8", errors="replace")
    raise JobSourceError(f"That link redirects too many times. {_PASTE_HINT}")


def _require_public_host(url: str) -> None:
    """Refuse links to this machine or a private network, including after a redirect."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise JobSourceError(f"That isn't a web link I can open. {_PASTE_HINT}")
    addresses = {info[4][0] for info in socket.getaddrinfo(parsed.hostname, None)}
    if not all(ipaddress.ip_address(a.split("%")[0]).is_global for a in addresses):
        raise JobSourceError(f"That link points to a private address. {_PASTE_HINT}")


def job_text_from_html(page: str) -> str:
    """Prefer the page's structured JobPosting data, then fall back to visible text."""
    return _structured_posting(page) or _visible_text(page)


def _structured_posting(page: str) -> str:
    blocks = re.findall(
        r"(?is)<script[^>]*application/ld\+json[^>]*>(.*?)</script>", page
    )
    for block in blocks:
        try:
            data = json.loads(block, strict=False)
        except json.JSONDecodeError:
            continue
        items = data if isinstance(data, list) else data.get("@graph", [data]) if isinstance(data, dict) else []
        for item in items:
            if not isinstance(item, dict) or "JobPosting" not in str(item.get("@type")):
                continue
            company = item.get("hiringOrganization")
            company = company.get("name") if isinstance(company, dict) else company
            description = _visible_text(html.unescape(str(item.get("description") or "")))
            if description:
                heading = [str(part) for part in (item.get("title"), company) if part]
                return "\n".join([*heading, description])
    return ""


def _visible_text(page: str) -> str:
    text = re.sub(r"(?is)<(script|style|noscript|template)\b[^>]*>.*?</\1>", " ", page)
    text = re.sub(r"(?s)<!--.*?-->", " ", text)
    text = re.sub(r"(?i)<li\b[^>]*>", "\n- ", text)
    text = re.sub(r"(?i)<br\s*/?>|</?(p|div|h[1-6]|ul|ol|tr|section)\b[^>]*>", "\n", text)
    text = html.unescape(re.sub(r"(?s)<[^>]+>", " ", text))
    lines = (re.sub(r"\s+", " ", line).strip() for line in text.splitlines())
    return "\n".join(line for line in lines if line and line != "-")
