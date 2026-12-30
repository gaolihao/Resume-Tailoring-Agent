import pymupdf
import pytest
from conftest import make_tailored
from docx import Document

from resume_agent.errors import JobSourceError
from resume_agent.graph import run_agent
from resume_agent.models import QualityReview
from resume_agent.streaming import stream_agent


def test_full_run_writes_three_formats_with_contact_details(use_llm, resume_path, job_text, tmp_path):
    use_llm()
    result = run_agent(str(resume_path), job_text, str(tmp_path))

    files = result["output_files"]
    with pymupdf.open(files["pdf"]) as pdf:
        pdf_text = "".join(page.get_text() for page in pdf)
    docx_text = "\n".join(p.text for p in Document(files["docx"]).paragraphs)
    txt = open(files["txt"], encoding="utf-8").read()
    for text in (pdf_text, docx_text, txt):
        assert text.startswith("Jordan Lee")
        assert "jordan.lee@email.com" in text
        assert "BrightCart" in text and "expense tracker" in text

    assert result["quality_review"].approved
    assert result["unresolved_issues"] == []
    assert result["evidence_notes"].endswith("Docker is supported.")
    assert "[unsupported] Kubernetes" in result["evidence_notes"]


def test_invented_claim_triggers_a_revision_even_if_the_llm_approves(
    use_llm, resume_path, job_text, tmp_path
):
    llm = use_llm(make_tailored(skills_section=["Python", "Kubernetes"]), make_tailored())
    result = run_agent(str(resume_path), job_text, str(tmp_path))

    assert result["revision_count"] == 2
    assert result["quality_review"].approved
    second_draft_prompt = [text for name, text in llm.prompts if name == "TailoredResume"][1]
    assert "“Kubernetes” is not in the original resume" in second_draft_prompt


def test_unfixed_claims_are_reported_not_hidden(use_llm, resume_path, job_text, tmp_path):
    use_llm(make_tailored(skills_section=["Python", "Kubernetes"]))
    result = run_agent(str(resume_path), job_text, str(tmp_path))
    assert result["revision_count"] == 3  # first draft plus two revisions
    assert any("Kubernetes" in issue for issue in result["unresolved_issues"])


def test_llm_rejection_is_kept(use_llm, resume_path, job_text, tmp_path):
    use_llm(reviews=[QualityReview(approved=False, issues=["Too vague"])] * 3)
    result = run_agent(str(resume_path), job_text, str(tmp_path))
    assert result["unresolved_issues"] == ["Too vague"]


def test_bad_job_input_stops_before_any_llm_call(resume_path, tmp_path):
    with pytest.raises(JobSourceError):
        run_agent(str(resume_path), "Software engineer", str(tmp_path))


def test_streaming_matches_the_graph(use_llm, resume_path, job_text, tmp_path):
    use_llm(make_tailored(skills_section=["Kubernetes"]), make_tailored())
    events = list(stream_agent(str(resume_path), job_text, str(tmp_path)))
    text = "\n".join(e["message"] for e in events[:-1])
    assert "Making a few revisions." in text
    assert "Draft looks accurate" in text
    assert "of 8" in text
    assert events[-1]["state"]["revision_count"] == 2


def test_long_resume_uses_more_pages(resume_text, tmp_path):
    from resume_agent.writers import write_pdf

    tailored = make_tailored(projects=[f"Project {i}: café “quotes” and long text " + "word " * 30 for i in range(40)])
    with pymupdf.open(write_pdf(tailored, ["Zoë Núñez"], tmp_path / "x.pdf")) as pdf:
        assert len(pdf) > 1
        text = "".join(page.get_text() for page in pdf)
    assert "Zoë Núñez" in text and "Project 39" in text
