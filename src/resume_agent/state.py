from __future__ import annotations

from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages

from resume_agent.models import GapAnalysis, JobAnalysis, QualityReview, TailoredResume


class AgentState(TypedDict, total=False):
    """Shared state flowing through the resume-tailoring graph."""

    resume_path: str
    job_source: str  # posting URL or the posting text itself
    resume_text: str
    job_text: str
    evidence_notes: str
    tool_trace: list[str]
    job_analysis: JobAnalysis
    gap_analysis: GapAnalysis
    tailored_resume: TailoredResume
    quality_review: QualityReview
    tailored_markdown: str
    output_path: str
    output_file_path: str
    output_files: dict[str, str]
    unresolved_issues: list[str]
    keyword_coverage: dict[str, int]
    revision_count: int
    messages: Annotated[list, add_messages]


def new_agent_state(resume_path: str, job_source: str, output_path: str) -> AgentState:
    return {
        "resume_path": resume_path,
        "job_source": job_source,
        "output_path": output_path,
        "revision_count": 0,
        "messages": [],
        "tool_trace": [],
        "evidence_notes": "",
    }
