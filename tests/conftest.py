from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from resume_agent import nodes, research_agent
from resume_agent.config import get_settings
from resume_agent.models import (
    ExperienceEntry,
    GapAnalysis,
    JobAnalysis,
    QualityReview,
    TailoredResume,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    """A made-up key keeps tests out of demo mode and away from a developer's .env."""
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setenv("DEMO_MODE", "false")
    get_settings.cache_clear()
    yield get_settings()
    get_settings.cache_clear()


@pytest.fixture
def resume_path() -> Path:
    return ROOT / "examples" / "sample_resume.txt"


@pytest.fixture
def resume_text(resume_path) -> str:
    return resume_path.read_text(encoding="utf-8")


@pytest.fixture
def job_text() -> str:
    return (ROOT / "examples" / "sample_job.txt").read_text(encoding="utf-8")


@pytest.fixture
def job() -> JobAnalysis:
    return JobAnalysis(
        title="Senior Software Engineer",
        company="Northstar Labs",
        must_have_skills=["Python", "TypeScript", "REST APIs", "AWS", "Docker"],
        nice_to_have_skills=["Kubernetes production experience"],
        keywords=["observability", "CI/CD"],
        summary="Backend platform role.",
    )


def make_tailored(**changes) -> TailoredResume:
    """A truthful rewrite of examples/sample_resume.txt."""
    values = {
        "professional_summary": "Software engineer with 6 years building Python backends on AWS.",
        "skills_section": ["Python", "TypeScript", "FastAPI", "AWS (EC2, S3, RDS, Lambda)", "RESTful APIs"],
        "experience_entries": [
            ExperienceEntry(
                role_lines=["Software Engineer II — BrightCart, Remote", "Jan 2022 – Present"],
                bullets=["Built FastAPI services used by 200,000 monthly users", "Cut p95 API latency by 28%"],
            ),
            ExperienceEntry(
                role_lines=["Software Engineer — Helio Health, Boston, MA", "Jun 2019 – Dec 2021"],
                bullets=["Developed Python microservices for patient scheduling"],
            ),
        ],
        "education": ["B.S. Computer Science — Northeastern University, 2019"],
        "projects": ["Personal expense tracker API (FastAPI + PostgreSQL + React)"],
        "changes_made": ["Moved AWS work up"],
    }
    return TailoredResume(**{**values, **changes})


class FakeLLM:
    """Stands in for Gemini: replays tool calls, then returns prepared objects."""

    def __init__(self, job: JobAnalysis, drafts: list[TailoredResume], reviews=None) -> None:
        self.job = job
        self.drafts = list(drafts)
        self.reviews = list(reviews or [])
        self.prompts: list[tuple[str, str]] = []
        self._turn = 0

    def bind_tools(self, tools):
        self.tools = tools
        return self

    def with_structured_output(self, schema):
        return _Structured(self, schema)

    def invoke(self, messages):
        self._turn += 1
        if self._turn == 1:
            calls = [("parse_resume", {}), ("read_job_posting", {})]
        elif self._turn == 2:
            calls = [("evidence_check", {"claim": "Docker"}), ("evidence_check", {"claim": "Kubernetes"})]
        else:
            # Gemini 3 returns content blocks rather than a plain string.
            return AIMessage(content=[{"type": "text", "text": "Docker is supported."}])
        return AIMessage(
            content="",
            tool_calls=[
                {"name": name, "args": args, "id": f"{self._turn}-{i}"}
                for i, (name, args) in enumerate(calls)
            ],
        )


class _Structured:
    def __init__(self, llm: FakeLLM, schema) -> None:
        self.llm, self.schema = llm, schema

    def invoke(self, messages):
        self.llm.prompts.append((self.schema.__name__, messages[-1].content))
        if self.schema is JobAnalysis:
            return self.llm.job
        if self.schema is GapAnalysis:
            return GapAnalysis(match_score=70, positioning_advice="Lead with AWS.")
        if self.schema is TailoredResume:
            return self.llm.drafts.pop(0) if len(self.llm.drafts) > 1 else self.llm.drafts[0]
        return self.llm.reviews.pop(0) if self.llm.reviews else QualityReview(approved=True)


@pytest.fixture
def use_llm(monkeypatch, job):
    def install(*drafts: TailoredResume, reviews=None) -> FakeLLM:
        llm = FakeLLM(job, list(drafts) or [make_tailored()], reviews)
        monkeypatch.setattr(nodes, "get_llm", lambda *a, **k: llm)
        monkeypatch.setattr(research_agent, "get_llm", lambda *a, **k: llm)
        return llm

    return install
