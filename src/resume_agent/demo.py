"""A scripted stand-in for Gemini, so the demo runs without an API key.

Only the model's answers are prepared, and only for the sample resume and job.
The tools, evidence checks, truth checks, revision loop and exports are the real
ones. The first draft contains two invented claims on purpose, to show the truth
checks catching them.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, ToolMessage

from resume_agent.models import (
    ExperienceEntry,
    GapAnalysis,
    GapItem,
    JobAnalysis,
    QualityReview,
    TailoredResume,
)

_CLAIMS = ("Python and TypeScript", "AWS Lambda, S3 and RDS", "Docker", "Infrastructure as code", "Kubernetes")

_JOB = JobAnalysis(
    title="Senior Software Engineer",
    company="Northstar Labs",
    seniority="senior",
    must_have_skills=["Python", "TypeScript", "REST APIs", "AWS", "Docker", "CI/CD", "SQL", "Infrastructure as code"],
    nice_to_have_skills=["LangChain", "Kubernetes"],
    keywords=["event-driven systems", "observability", "code review", "incident response"],
    responsibilities=["Own backend services end to end", "Improve reliability and latency", "Mentor teammates"],
    summary="A platform role owning backend services on AWS, with a focus on reliability and mentoring.",
)

_GAPS = GapAnalysis(
    match_score=74,
    matched_keywords=["Python", "TypeScript", "REST APIs", "AWS", "Docker", "CI/CD", "SQL"],
    missing_keywords=["Infrastructure as code", "Kubernetes", "LangChain"],
    gaps=[
        GapItem(
            requirement="Event-driven systems",
            status="partial_match",
            evidence="Background jobs for order events at BrightCart",
            suggestion="Lead with the order-event work.",
        ),
        GapItem(
            requirement="Kubernetes",
            status="missing",
            evidence="Not in the resume",
            suggestion="Leave it out.",
        ),
    ],
    positioning_advice="Lead with AWS reliability work and mentoring. Do not claim Kubernetes.",
)

_BRIGHTCART = [
    "Built and maintained FastAPI services behind checkout and inventory, used by 200k monthly users",
    "Designed REST APIs and event-driven background jobs for orders; reduced p95 API latency by 28%",
    "Migrated key workloads to AWS Lambda and RDS, and shipped more often with GitHub Actions CI/CD",
    "Improved observability with structured logging and dashboards that cut time to detect production issues",
    "Mentored 2 junior engineers through design reviews and pair programming",
]
_HELIO = [
    "Developed Python microservices for patient scheduling and notifications",
    "Wrote SQL queries and indexes that sped up weekly operations reports by about 40%",
    "Containerized services with Docker and supported staging releases",
    "Worked with product managers to deliver HIPAA-conscious features",
]


def _draft(*, invented: bool) -> TailoredResume:
    skills = ["Python", "TypeScript", "JavaScript", "FastAPI", "REST APIs", "AWS (EC2, S3, RDS, Lambda)"]
    skills += ["Docker", "GitHub Actions", "PostgreSQL", "Redis", "React", "pytest"]
    brightcart = list(_BRIGHTCART)
    if invented:
        skills.append("Kubernetes")
        brightcart[1] = brightcart[1].replace("28%", "45%")
    return TailoredResume(
        professional_summary=(
            "Software engineer with 6 years of experience building Python backends and REST APIs on AWS. "
            "Focused on reliable services, clean architecture and shipping with cross-functional teams."
        ),
        skills_section=skills,
        experience_entries=[
            ExperienceEntry(
                role_lines=["Software Engineer II — BrightCart, Remote", "Jan 2022 – Present"],
                bullets=brightcart,
            ),
            ExperienceEntry(
                role_lines=["Software Engineer — Helio Health, Boston, MA", "Jun 2019 – Dec 2021"],
                bullets=_HELIO,
            ),
        ],
        projects=[
            "Personal expense tracker API (FastAPI + PostgreSQL + React)",
            "Chatbot prototype using OpenAI APIs for FAQ routing",
        ],
        education=["B.S. Computer Science — Northeastern University, 2019"],
        changes_made=[
            "Moved AWS and API work to the top of the skills list",
            "Used the posting's words for event-driven and observability work already in the resume",
            "Left out Kubernetes and infrastructure as code, which the resume does not show",
        ]
        if not invented
        else ["Moved AWS and API work to the top of the skills list", "Added skills from the posting"],
        keywords_injected=["event-driven", "observability", "REST APIs"],
    )


class DemoLLM:
    """Implements the two model interfaces the agent uses."""

    def bind_tools(self, tools) -> DemoLLM:
        return self

    def with_structured_output(self, schema) -> _DemoAnswer:
        return _DemoAnswer(schema)

    def invoke(self, messages) -> AIMessage:
        done = {message.name for message in messages if isinstance(message, ToolMessage)}
        if not done:
            calls = [("parse_resume", {}), ("read_job_posting", {})]
        elif "evidence_check" not in done:
            calls = [("evidence_check", {"claim": claim}) for claim in _CLAIMS]
        else:
            return AIMessage(content="The core backend skills are supported. Kubernetes is not.")
        return AIMessage(
            content="",
            tool_calls=[
                {"name": name, "args": args, "id": f"demo-{len(done)}-{i}"}
                for i, (name, args) in enumerate(calls)
            ],
        )


class _DemoAnswer:
    def __init__(self, schema) -> None:
        self.schema = schema

    def invoke(self, messages):
        if self.schema is JobAnalysis:
            return _JOB
        if self.schema is GapAnalysis:
            return _GAPS
        if self.schema is TailoredResume:
            return _draft(invented="Revision notes from quality review" not in messages[-1].content)
        return QualityReview(approved=True)
