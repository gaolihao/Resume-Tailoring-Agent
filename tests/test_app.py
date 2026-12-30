from pathlib import Path

from conftest import ROOT, make_tailored
from streamlit.testing.v1 import AppTest


def _app() -> AppTest:
    return AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()


def _text(app: AppTest) -> str:
    return "\n".join(item.value for item in app.markdown)


def test_sample_run_offers_downloads_then_starts_over(use_llm):
    use_llm()
    app = _app()
    app.button(key="sample_resume").click().run()
    app.button(key="sample_job").click().run()

    assert not app.exception
    assert "All done." in _text(app)
    work_dir = Path(app.session_state["work_dir"])
    assert {p.suffix for p in (work_dir / "output").iterdir()} == {".txt", ".docx", ".pdf"}

    next(b for b in app.button if b.label == "Start over").click().run()
    assert not work_dir.exists()
    assert app.session_state["resume_path"] is None


def test_unconfirmed_claims_are_shown(use_llm):
    use_llm(make_tailored(skills_section=["Kubernetes"]))
    app = _app()
    app.button(key="sample_resume").click().run()
    app.button(key="sample_job").click().run()
    assert "Done, but check these first" in _text(app)


def test_visitors_get_separate_folders(use_llm):
    use_llm()
    folders = set()
    for _ in range(2):
        app = _app()
        app.button(key="sample_resume").click().run()
        app.button(key="sample_job").click().run()
        folders.add(app.session_state["work_dir"])
    assert len(folders) == 2


def test_short_job_text_gets_a_plain_message(use_llm):
    use_llm()
    app = _app()
    app.button(key="sample_resume").click().run()
    app.chat_input[0].set_value("hello").run()
    assert not app.exception
    assert "too short to be a job description" in _text(app)
