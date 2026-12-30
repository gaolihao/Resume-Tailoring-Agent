from __future__ import annotations

from html import escape
from pathlib import Path

import pymupdf
from docx import Document
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
from docx.shared import Inches, Pt

from resume_agent.models import JobAnalysis, TailoredResume


def _skill_lines(tailored: TailoredResume) -> list[str]:
    """Keep 'Languages: …' groups on their own lines; join plain skills into one."""
    skills = [skill.strip() for skill in tailored.skills_section if skill.strip()]
    if any(":" in skill for skill in skills):
        return skills
    return [", ".join(skills)] if skills else []


def _list_sections(tailored: TailoredResume) -> list[tuple[str, list[str]]]:
    sections = [
        ("Projects", tailored.projects),
        ("Education", tailored.education),
        ("Additional", tailored.additional_sections),
    ]
    return [(title, items) for title, items in sections if items]


def tailored_to_plain_text(tailored: TailoredResume, header: list[str] | None = None) -> str:
    """Plain-text resume suitable for .txt download."""
    lines = [*(header or []), "", "PROFESSIONAL SUMMARY", tailored.professional_summary, ""]
    if _skill_lines(tailored):
        lines.extend(["SKILLS", *_skill_lines(tailored), ""])
    lines.append("EXPERIENCE")
    for entry in tailored.experience_entries:
        lines.extend([*entry.role_lines, *(f"- {bullet}" for bullet in entry.bullets), ""])
    for title, items in _list_sections(tailored):
        lines.extend([title.upper(), *(f"- {item}" for item in items), ""])
    return "\n".join(lines).strip() + "\n"


def tailored_to_markdown(
    tailored: TailoredResume,
    job: JobAnalysis | None = None,
    *,
    header: list[str] | None = None,
    include_audit: bool = True,
) -> str:
    lines: list[str] = []
    if job and include_audit:
        target = f"{job.title} @ {job.company}" if job.company else job.title
        lines.extend([f"# Tailoring report — {target}", ""])

    if header:
        lines.extend([f"**{header[0]}**", *(f"\n{line}" for line in header[1:]), ""])
    lines.extend(["## Professional Summary", tailored.professional_summary, ""])
    lines.extend(["## Skills", *(f"{line}\n" for line in _skill_lines(tailored)), "## Experience"])
    for entry in tailored.experience_entries:
        lines.extend(f"**{line}**\n" for line in entry.role_lines)
        lines.extend([*(f"- {bullet}" for bullet in entry.bullets), ""])
    for title, items in _list_sections(tailored):
        lines.extend([f"## {title}", *(f"- {item}" for item in items), ""])

    if include_audit:
        lines.extend(["## Changes Made", *(f"- {change}" for change in tailored.changes_made)])
        if tailored.keywords_injected:
            lines.extend(["", "## Keywords Incorporated", ", ".join(tailored.keywords_injected)])
    return "\n".join(lines).strip() + "\n"


def write_docx(tailored: TailoredResume, header: list[str], path: Path) -> Path:
    """Single-column Word file with real headings and lists, which screening tools can read."""
    doc = Document()
    for section in doc.sections:
        section.left_margin = section.right_margin = Inches(0.8)
        section.top_margin = section.bottom_margin = Inches(0.7)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(2)

    for index, line in enumerate(header):
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
        run = paragraph.add_run(line)
        if index == 0:
            run.bold = True
            run.font.size = Pt(16)

    doc.add_heading("Professional Summary", level=2)
    doc.add_paragraph(tailored.professional_summary)
    if _skill_lines(tailored):
        doc.add_heading("Skills", level=2)
        for line in _skill_lines(tailored):
            doc.add_paragraph(line)
    doc.add_heading("Experience", level=2)
    for entry in tailored.experience_entries:
        for line in entry.role_lines:
            paragraph = doc.add_paragraph()
            paragraph.paragraph_format.keep_with_next = True
            paragraph.add_run(line).bold = True
        for bullet in entry.bullets:
            doc.add_paragraph(bullet, style="List Bullet")
    for title, items in _list_sections(tailored):
        doc.add_heading(title, level=2)
        for item in items:
            doc.add_paragraph(item, style="List Bullet")

    doc.save(str(path))
    return path


_PDF_CSS = """
body { font-family: sans-serif; font-size: 10pt; line-height: 1.3; }
h1 { font-size: 16pt; text-align: center; margin: 0 0 2pt 0; }
h2 { font-size: 11.5pt; margin: 9pt 0 3pt 0; }
p { margin: 0 0 2pt 0; }
p.contact { text-align: center; }
p.role { font-weight: bold; margin-top: 4pt; }
ul { margin: 0 0 3pt 0; padding-left: 14pt; }
li { margin: 0 0 1.5pt 0; }
"""


def _to_html(tailored: TailoredResume, header: list[str]) -> str:
    def bullets(items: list[str]) -> str:
        return "<ul>" + "".join(f"<li>{escape(item)}</li>" for item in items) + "</ul>" if items else ""

    parts = [f"<h1>{escape(header[0])}</h1>"] if header else []
    parts.extend(f'<p class="contact">{escape(line)}</p>' for line in header[1:])
    parts.append(f"<h2>Professional Summary</h2><p>{escape(tailored.professional_summary)}</p>")
    if _skill_lines(tailored):
        parts.append("<h2>Skills</h2>")
        parts.extend(f"<p>{escape(line)}</p>" for line in _skill_lines(tailored))
    parts.append("<h2>Experience</h2>")
    for entry in tailored.experience_entries:
        parts.extend(f'<p class="role">{escape(line)}</p>' for line in entry.role_lines)
        parts.append(bullets(entry.bullets))
    for title, items in _list_sections(tailored):
        parts.append(f"<h2>{title}</h2>{bullets(items)}")
    return "".join(parts)


def write_pdf(tailored: TailoredResume, header: list[str], path: Path) -> Path:
    """Letter-size PDF with selectable text; long lines wrap and long resumes paginate."""
    page = pymupdf.paper_rect("letter")
    content = page + (50, 45, -50, -45)
    story = pymupdf.Story(html=_to_html(tailored, header), user_css=_PDF_CSS)
    writer = pymupdf.DocumentWriter(str(path))
    more = True
    while more:
        device = writer.begin_page(page)
        more, _ = story.place(content)
        story.draw(device)
        writer.end_page()
    writer.close()
    return path


def export_tailored_resume(
    tailored: TailoredResume,
    header: list[str],
    out_dir: Path,
    job: JobAnalysis | None = None,
) -> dict[str, Path]:
    """Write the tailored resume as TXT, DOCX and PDF."""
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / f"resume_{_slug(job.title if job else 'tailored')}"

    txt = base.with_suffix(".txt")
    txt.write_text(tailored_to_plain_text(tailored, header), encoding="utf-8")
    return {
        "txt": txt,
        "docx": write_docx(tailored, header, base.with_suffix(".docx")),
        "pdf": write_pdf(tailored, header, base.with_suffix(".pdf")),
    }


def _slug(value: str) -> str:
    cleaned = "".join(ch.lower() if ch.isalnum() else "_" for ch in value)
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_")[:60] or "tailored"
