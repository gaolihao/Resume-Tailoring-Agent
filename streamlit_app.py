"""Streamlit chat UI for the resume tailoring LangGraph agent."""

from __future__ import annotations

import html
import logging
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import streamlit as st
from streamlit.elements.widgets.chat import ChatInputValue

# Hosts such as Streamlit Community Cloud install requirements.txt but not this package.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from resume_agent.config import get_settings
from resume_agent.errors import JobSourceError
from resume_agent.parsers import extract_resume_text
from resume_agent.streaming import StepwiseAgent

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent
SAMPLE_RESUME = ROOT / "examples" / "sample_resume.txt"
SAMPLE_JOB = ROOT / "examples" / "sample_job.txt"
UPLOAD_ROOT = Path(tempfile.gettempdir()) / "resume_agent_uploads"
UPLOAD_LIFETIME_SECONDS = 6 * 60 * 60

RESUME_TYPES = ["pdf", "docx", "txt", "md"]

WELCOME = (
    "Attach your resume below as a PDF, Word or text file, or click "
    "**Use sample resume** to try it out."
)

DEMO_NOTICE = (
    "**Demo.** The AI's answers were prepared in advance for this sample. The evidence checks, "
    "truth checks, revisions and file exports run for real. "
    "[Get the code](https://github.com/gaolihao/Resume-Tailoring-Agent) to use your own resume."
)

# Prepared answers return at once, so pause long enough to read each step.
DEMO_STEP_SECONDS = 0.8

STYLE_FILE = ROOT / "assets" / "style.css"

PROMPT_NEED_RESUME = (
    "Please attach your resume file here, or click **Use sample resume** below."
)

PROMPT_NEED_JOB = (
    "Now paste the job description you're applying to, send a link to the posting, "
    "or click **Use sample job** below."
)


def _demo_mode() -> bool:
    """Demo mode is on when requested, or when there is no API key to use."""
    settings = get_settings()
    if not settings.api_key:
        settings.demo_mode = True
    return settings.demo_mode


def _init_session() -> None:
    defaults = {
        "messages": [] if _demo_mode() else [{"role": "assistant", "content": WELCOME}],
        "resume_path": None,
        "resume_label": None,
        "last_result": None,
        "pending_job": None,
        "job_run_phase": None,
        "agent_runner": None,
        "agent_executing_step": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _has_resume() -> bool:
    return bool(st.session_state.get("resume_path"))


def _session_dir() -> Path:
    """A private folder per visitor, so two people's resumes can never mix."""
    existing = st.session_state.get("work_dir")
    if existing and Path(existing).is_dir():
        return Path(existing)
    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    _delete_old_uploads()
    st.session_state.work_dir = tempfile.mkdtemp(dir=UPLOAD_ROOT)
    return Path(st.session_state.work_dir)


def _delete_old_uploads() -> None:
    cutoff = time.time() - UPLOAD_LIFETIME_SECONDS
    for folder in UPLOAD_ROOT.iterdir():
        try:
            if folder.is_dir() and folder.stat().st_mtime < cutoff:
                shutil.rmtree(folder, ignore_errors=True)
        except OSError:
            continue


def _start_over() -> None:
    work_dir = st.session_state.get("work_dir")
    if work_dir:
        shutil.rmtree(work_dir, ignore_errors=True)
    st.session_state.clear()


def _save_upload(uploaded_file) -> Path:
    dest = _session_dir() / f"resume{Path(uploaded_file.name).suffix.lower()}"
    dest.write_bytes(uploaded_file.getbuffer())
    return dest


def _append(role: str, content: str) -> None:
    st.session_state.messages.append({"role": role, "content": content})


def _set_resume(path: Path, label: str) -> None:
    st.session_state.resume_path = str(path)
    st.session_state.resume_label = label
    if not _demo_mode():
        _append("assistant", f"I've loaded **{label}**.\n\n{PROMPT_NEED_JOB}")


def _use_sample_resume() -> None:
    _set_resume(SAMPLE_RESUME, "sample_resume.txt")


def _submit_sample_resume(user_display: str = "Use sample resume") -> None:
    _append("user", user_display)
    _use_sample_resume()


def _submit_sample_job(user_display: str = "Use sample job") -> None:
    sample_job = SAMPLE_JOB.read_text(encoding="utf-8")
    _handle_job_submission(
        sample_job,
        user_display=user_display,
        show_job_preview=True,
    )


def _start_demo() -> None:
    _use_sample_resume()
    st.session_state.pending_job = SAMPLE_JOB.read_text(encoding="utf-8")
    st.session_state.job_run_phase = "preview"


def _agent_busy() -> bool:
    return bool(
        st.session_state.get("pending_job") or st.session_state.get("agent_runner")
    )


def _render_quick_actions() -> None:
    if _agent_busy():
        return

    if not _has_resume():
        if st.button("Use sample resume", key="sample_resume"):
            _submit_sample_resume()
            st.rerun()
    elif not st.session_state.get("last_result"):
        if st.button("Use sample job", key="sample_job"):
            _submit_sample_job()


PROGRESS_MARKER = "<!--agent-progress-->"


def _progress_html(label: str) -> str:
    safe_label = label.rstrip(".")
    return f"""{PROGRESS_MARKER}
<style>
@keyframes agentDotPulse {{
  0%, 80%, 100% {{ opacity: 0.2; }}
  40% {{ opacity: 1; }}
}}
.agent-dot {{
  animation: agentDotPulse 1.4s infinite ease-in-out both;
  font-weight: bold;
}}
.agent-dot:nth-child(2) {{ animation-delay: 0.2s; }}
.agent-dot:nth-child(3) {{ animation-delay: 0.4s; }}
</style>
<p><strong>{safe_label}<span aria-hidden="true"><span class="agent-dot">.</span><span class="agent-dot">.</span><span class="agent-dot">.</span></span></strong></p>"""


def _is_progress_message(content: str) -> bool:
    return content.startswith(PROGRESS_MARKER)


EVIDENCE_LINE = re.compile(r"\[(supported|unsupported)\] (.+?) \(matched: .*\)$", re.MULTILINE)


MATCH_TAG = re.compile(r"- \[(strong match|partial match|missing|transferable)\] ")


def _friendly_step(content: str) -> str:
    """Show the bracketed tags in a step as labels."""
    labels = {"supported": ":green-badge[Found]", "unsupported": ":orange-badge[Not found]"}
    content = EVIDENCE_LINE.sub(lambda m: f"{labels[m[1]]} {m[2]}", content)
    return MATCH_TAG.sub(lambda m: f"- :gray-badge[{m[1].capitalize()}] ", content)


def _message_kind(message: dict) -> str:
    content = message["content"]
    if message["role"] == "user":
        return "user"
    if _is_progress_message(content):
        return "progress"
    if "Found issues to fix" in content or content.startswith("**Done, but check"):
        return "caught"
    return "step"


def _render_message(index: int, message: dict) -> None:
    # The key gives each kind of message its own CSS class.
    content = message["content"]
    with st.container(key=f"{_message_kind(message)}_{index}"):
        if _is_progress_message(content):
            st.html(content[len(PROGRESS_MARKER) :].strip(), unsafe_allow_javascript=False)
        else:
            st.markdown(_friendly_step(content))


def _render_messages(*, finished: bool) -> None:
    messages = list(enumerate(st.session_state.messages))
    if not finished:
        for index, message in messages:
            _render_message(index, message)
        return
    # Once done, keep the outcome and any caught claims in view and fold the rest away.
    shown = [m for m in messages[:-1] if _message_kind(m[1]) == "caught"] + messages[-1:]
    for index, message in shown:
        _render_message(index, message)
    with st.expander("See every step"):
        for index, message in messages:
            if (index, message) not in shown:
                _render_message(index, message)


HEADING = re.compile(r"[A-Z][A-Z &/]{3,}")


def _plain_resume_html(text: str) -> str:
    """Lay out a plain-text resume as a printed page."""
    parts = []
    for i, line in enumerate(text.strip().splitlines()):
        safe = html.escape(line.strip())
        if not safe:
            continue
        if i == 0:
            parts.append(f"<h2>{safe}</h2>")
        elif HEADING.fullmatch(line.strip()):
            parts.append(f"<h3>{safe.capitalize()}</h3>")
        elif line.lstrip().startswith(("- ", "• ")):
            parts.append(f'<p class="bullet">{safe[2:]}</p>')
        else:
            parts.append(f"<p>{safe}</p>")
    return "".join(parts)


def _tailored_resume_html(result: dict, original: str) -> str:
    """The tailored resume as a page, with new or changed lines marked."""
    text = Path(result["output_files"]["txt"]).read_text(encoding="utf-8", errors="replace")
    page = _plain_resume_html(text)
    before = {re.sub(r"\W+", "", html.escape(line)).lower() for line in original.splitlines()}

    def mark(match: re.Match) -> str:
        if re.sub(r"\W+", "", match[2]).lower() in before:
            return match[0]
        return f"{match[1]}<mark>{match[2]}</mark></p>"

    return re.sub(r'(<p(?: class="bullet")?>)(.*?)</p>', mark, page)


def _render_paper() -> None:
    """The resume itself: the original while working, the tailored one when done."""
    result = st.session_state.get("last_result")
    path = st.session_state.get("resume_path") or (str(SAMPLE_RESUME) if _demo_mode() else None)
    if not path:
        st.html(
            '<div class="paper paper-empty"><h2>Your resume will appear here</h2>'
            "<p>PDF, Word and text files all work.</p></div>"
        )
        return

    original = extract_resume_text(Path(path))
    if result and Path((result.get("output_files") or {}).get("txt", "")).is_file():
        label = "Tailored resume. New or reworded lines are marked."
        page = _tailored_resume_html(result, original)
    else:
        label = "Sample resume" if path == str(SAMPLE_RESUME) else "Your resume"
        page = _plain_resume_html(original)
    st.html(f'<p class="paper-label">{label}</p><div class="paper">{page}</div>')


def _render_demo_start() -> None:
    job = SAMPLE_JOB.read_text(encoding="utf-8")
    title = job.splitlines()[0].lstrip("# ")
    with st.container(key="posting"):
        st.markdown(f"**The job**\n\n{title}  \nNorthstar Labs, remote")
        with st.expander("Read the job posting"):
            st.markdown(re.sub(r"^#+ (.+)$", r"**\1**", job, flags=re.MULTILINE))
    st.markdown(
        "The first draft contains two made-up claims. "
        "The agent has to catch both and fix them before you get the file."
    )
    if st.button(
        "Tailor this resume", type="primary", key="run_demo", use_container_width=True
    ):
        _start_demo()
        st.rerun()


def _render_scores(result: dict) -> None:
    coverage = result.get("keyword_coverage")
    gaps = result.get("gap_analysis")
    if not coverage or not gaps:
        return
    figures = [
        (f"{coverage['before']} → {coverage['after']}", f"of {coverage['total']} job keywords"),
        (f"{gaps.match_score}%", "match with the job"),
    ]
    caught = sum(
        message["content"].count("\n  - ")
        for message in st.session_state.messages
        if "Found issues to fix" in message["content"]
    )
    if caught:
        figures.insert(0, (str(caught), f"made-up claim{'s' if caught > 1 else ''} caught"))
    cells = "".join(f"<div><strong>{value}</strong><span>{text}</span></div>" for value, text in figures)
    st.html(f'<div class="scores">{cells}</div>')


def _format_result_markdown(result: dict) -> str:
    issues = result.get("unresolved_issues") or []
    if issues:
        listed = "\n".join(f"- {issue}" for issue in issues)
        return (
            "**Done, but check these first.** I couldn't confirm them from your original "
            f"resume:\n\n{listed}"
        )
    return "**All done.** Read your tailored resume through before you send it."


DOWNLOADS = {
    "pdf": ("PDF", "application/pdf"),
    "docx": (
        "Word",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ),
    "txt": ("Text", "text/plain"),
}


def _download_name(kind: str) -> str:
    stem = Path(st.session_state.get("resume_label") or "resume").stem
    return f"{stem}_tailored.{kind}"


def _render_output_actions(result: dict) -> None:
    primary = result.get("output_file_path")
    if not primary or not Path(primary).exists():
        return

    files = result.get("output_files") or {}

    columns = st.columns([2, 1, 1])
    for column, (kind, (label, mime)) in zip(columns, DOWNLOADS.items(), strict=True):
        path = Path(files.get(kind, ""))
        if path.is_file():
            column.download_button(
                f"Download {label}" if kind == "pdf" else label,
                data=path.read_bytes(),
                file_name=_download_name(kind),
                mime=mime,
                use_container_width=True,
                type="primary" if kind == "pdf" else "secondary",
                key=f"download_{kind}",
            )
    st.button("Start over", on_click=_start_over, type="tertiary")
    if not _demo_mode():
        st.caption("To try another job with the same resume, paste its description below.")


def _append_step(content: str) -> None:
    """Append an assistant message and render it as its own step."""
    _append("assistant", content)
    _render_message(len(st.session_state.messages) - 1, st.session_state.messages[-1])


def _replace_last_assistant(content: str) -> None:
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
        st.session_state.messages[-1]["content"] = content
    else:
        _append("assistant", content)


def _append_progress_step(label: str) -> None:
    _append_step(_progress_html(label))


def _read_uploaded_text(uploaded_file) -> str:
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix in {".txt", ".md"}:
        return uploaded_file.getvalue().decode("utf-8", errors="replace").strip()
    raise ValueError(
        "For the job description, paste the text directly or upload a .txt / .md file."
    )


def _handle_resume_file(uploaded_file) -> None:
    suffix = Path(uploaded_file.name).suffix.lower().lstrip(".")
    if suffix not in RESUME_TYPES:
        _append(
            "assistant",
            f"That file type isn't supported. Please upload: {', '.join(RESUME_TYPES)}.",
        )
        return
    path = _save_upload(uploaded_file)
    try:
        extract_resume_text(path)
    except Exception:
        _append(
            "assistant",
            "I couldn't read any text in that file. It may be a scan or password-protected. "
            "Please try another PDF, a Word (.docx) file, or a text file.",
        )
        return
    _set_resume(path, uploaded_file.name)


def _format_job_preview(job_text: str) -> str:
    return f"**Job description:**\n\n{job_text.strip()}"


def _queue_job_run(
    job_text: str,
    *,
    user_display: str,
    show_job_preview: bool = False,
    append_user: bool = True,
) -> None:
    """Show the user's input (and job text when using sample) before running."""
    if append_user:
        _append("user", user_display)
    if show_job_preview:
        _append("assistant", _format_job_preview(job_text))
    st.session_state.last_result = None
    st.session_state.pending_job = job_text.strip()
    st.session_state.job_run_phase = "preview"


def _error_message(exc: Exception) -> str:
    if isinstance(exc, JobSourceError):
        return str(exc)
    logger.exception("Agent run failed")
    if "API_KEY is not set" in str(exc):
        return "This app has no Gemini API key yet. Set `GOOGLE_API_KEY`, then try again."
    return (
        "Something went wrong while contacting the AI model. Please try again in a minute. "
        "If you run this app yourself, check the log and that `GOOGLE_API_KEY` is valid."
    )


def _process_pending_job() -> None:
    job_text = st.session_state.get("pending_job")
    if not job_text or not _has_resume():
        return

    phase = st.session_state.get("job_run_phase")

    if phase == "preview":
        st.session_state.job_run_phase = "running"
        out_dir = _session_dir() / "output"
        st.session_state.agent_runner = StepwiseAgent(
            resume_path=st.session_state.resume_path,
            job_source=job_text.strip(),
            output_path=str(out_dir),
        )
        st.rerun()

    runner = st.session_state.get("agent_runner")
    if phase != "running" or runner is None:
        return

    try:
        if st.session_state.get("agent_executing_step"):
            if _demo_mode():
                time.sleep(DEMO_STEP_SECONDS)
            message, done = runner.run_next()
            if message:
                _replace_last_assistant(message)
            st.session_state.agent_executing_step = False
        else:
            progress_label = runner.current_progress_label()
            if progress_label:
                _append_progress_step(progress_label)
                st.session_state.agent_executing_step = True
                st.rerun()
                return

            message, done = runner.run_next()
            if message:
                _append_step(message)

        if done:
            st.session_state.pop("pending_job", None)
            st.session_state.job_run_phase = None
            st.session_state.agent_runner = None
            st.session_state.agent_executing_step = False
            st.session_state.last_result = runner.state
            _append_step(_format_result_markdown(runner.state))
            st.rerun()
            return

        st.rerun()
    except Exception as exc:
        st.session_state.pop("pending_job", None)
        st.session_state.job_run_phase = None
        st.session_state.agent_runner = None
        st.session_state.agent_executing_step = False
        st.session_state.last_result = None
        message = _error_message(exc)
        last = st.session_state.messages[-1]["content"]
        if _is_progress_message(last):
            _replace_last_assistant(message)
        else:
            _append_step(message)
        st.rerun()


def _handle_job_submission(
    job_text: str,
    *,
    user_display: str | None = None,
    show_job_preview: bool = False,
) -> None:
    if not _has_resume():
        _append("assistant", PROMPT_NEED_RESUME)
        return

    job_text = job_text.strip()
    if not job_text:
        return

    display = user_display if user_display is not None else job_text
    _queue_job_run(
        job_text,
        user_display=display,
        show_job_preview=show_job_preview,
    )
    st.rerun()


def _handle_resume_step(text: str, files: list) -> None:
    """Step 1: accept only a resume upload or `sample`."""
    if text.lower() == "sample":
        _submit_sample_resume(text)
        st.rerun()
        return

    if files:
        _append("user", f"📎 {files[0].name}")
        _handle_resume_file(files[0])
        if text:
            st.session_state.messages[-1]["content"] += (
                "\n\nSend the job description in your next message."
            )
        return

    if text:
        _append("user", text)
    _append("assistant", PROMPT_NEED_RESUME)


def _handle_job_step(text: str, files: list) -> None:
    """Step 2: accept job description text, URL, JD file, or `sample`."""
    if files:
        try:
            job_from_file = _read_uploaded_text(files[0])
        except ValueError as exc:
            _append("assistant", str(exc))
            return
        _handle_job_submission(
            job_from_file,
            user_display=f"📎 {files[0].name}",
            show_job_preview=True,
        )
        return

    if text.lower() == "sample":
        _submit_sample_job(text)
        return

    if text:
        _handle_job_submission(text)
        return

    _append("assistant", PROMPT_NEED_JOB)


def _handle_chat_input(prompt: ChatInputValue) -> None:
    text = (prompt.text or "").strip()
    files = prompt.files or []

    if not _has_resume():
        _handle_resume_step(text, files)
        return

    _handle_job_step(text, files)


def _chat_placeholder() -> str:
    if not _has_resume():
        return "Attach your resume..."
    return "Paste the job description or URL..."


def main() -> None:
    st.set_page_config(
        page_title="Resume Tailoring Agent", page_icon=":material/description:", layout="wide"
    )
    st.html(f"<style>{STYLE_FILE.read_text(encoding='utf-8')}</style>")
    _init_session()

    with st.container(key="intro"):
        st.title("Tailor your resume without making things up", anchor=False)
        st.markdown(
            DEMO_NOTICE
            if _demo_mode()
            else "An AI agent rewrites your resume for one job, then checks every claim "
            "against the original."
        )

    paper, side = st.columns([1.15, 1], gap="large")
    with paper:
        _render_paper()
    with side:
        _render_side()


def _render_side() -> None:
    result = st.session_state.get("last_result")
    # One replaceable slot, so nothing from the start view lingers beside the first steps.
    top = st.empty()
    if result:
        with top.container():
            _render_scores(result)
            _render_output_actions(result)
    elif _demo_mode() and not _agent_busy():
        with top.container():
            _render_demo_start()

    _render_messages(finished=bool(result))

    if not _demo_mode():
        _render_quick_actions()

    prompt = None
    if not _demo_mode():
        prompt = st.chat_input(
            _chat_placeholder(),
            accept_file=True,
            file_type=RESUME_TYPES,
        )
    if prompt:
        _handle_chat_input(prompt)
        st.rerun()

    _process_pending_job()


if __name__ == "__main__":
    main()
