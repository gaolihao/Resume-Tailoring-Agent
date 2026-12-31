from conftest import ROOT
from streamlit.testing.v1 import AppTest

from resume_agent.graph import run_agent


def test_demo_catches_its_invented_claims_and_fixes_them(settings, resume_path, job_text, tmp_path):
    settings.demo_mode = True
    result = run_agent(str(resume_path), job_text, str(tmp_path))
    assert result["revision_count"] == 2
    assert result["quality_review"].approved
    assert result["unresolved_issues"] == []
    assert "[unsupported] Kubernetes" in result["evidence_notes"]
    text = open(result["output_files"]["txt"], encoding="utf-8").read()
    assert "Kubernetes" not in text and "45%" not in text and "28%" in text


def test_app_without_a_key_runs_the_labelled_demo(settings):
    settings.google_api_key = settings.gemini_api_key = ""
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
    assert "answers were prepared in advance" in "\n".join(item.value for item in app.markdown)
    assert not app.chat_input  # visitors can't upload a resume to the demo
    app.button(key="run_demo").click().run()
    text = "\n".join(item.value for item in app.markdown)
    assert not app.exception
    assert "“Kubernetes” is not in the original resume" in text
    assert "number 45 is not in the original resume" in text
    assert "All done." in text
