import pytest
from conftest import make_tailored

from resume_agent.guardrails import find_unsupported_claims, keyword_coverage
from resume_agent.header import extract_header
from resume_agent.models import ExperienceEntry
from resume_agent.tools import check_evidence


def test_truthful_rewrite_passes(resume_text, job):
    assert find_unsupported_claims(resume_text, make_tailored(), job) == []


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"professional_summary": "Engineer with 9 years of experience."}, "number 9"),
        ({"skills_section": ["Python", "Kubernetes"]}, "Kubernetes"),
        ({"skills_section": ["Cloud: AWS, Terraform"]}, "Terraform"),
        ({"professional_summary": "Runs Kubernetes in production."}, "comes from the posting"),
        (
            {"experience_entries": [ExperienceEntry(role_lines=["Staff Engineer — Google, NYC"], bullets=[])]},
            "does not match a role",
        ),
        ({"projects": ["Expense tracker with 5,000 users"]}, "number 5,000"),
    ],
)
def test_inventions_are_caught(resume_text, job, changes, expected):
    issues = find_unsupported_claims(resume_text, make_tailored(**changes), job)
    assert any(expected in issue for issue in issues), issues


def test_java_is_not_supported_by_javascript():
    assert check_evidence("Java", "Built apps in JavaScript")["status"] == "unsupported"


def test_generic_words_do_not_support_a_missing_skill(resume_text):
    assert check_evidence("Kubernetes production experience", resume_text)["status"] == "unsupported"


@pytest.mark.parametrize(
    ("claim", "resume"),
    [
        ("Docker", "Shipped with Docker."),
        ("R", "Languages: R, Python"),
        ("C++", "Wrote C++ and C#."),
        ("CI/CD", "GitHub Actions CI/CD"),
        ("RESTful APIs", "Designed REST API endpoints"),
        ("Postgres", "Tuned PostgreSQL queries"),
        ("Node.js", "Built Node.js servers"),
    ],
)
def test_evidence_check_finds_real_skills(claim, resume):
    assert check_evidence(claim, resume)["status"] == "supported"


def test_keyword_coverage_counts_each_term_once(resume_text, job):
    covered, total = keyword_coverage(job, resume_text)
    assert total == 8
    assert covered == 6  # everything except Kubernetes and observability


def test_header_keeps_name_and_contact_line(resume_text):
    assert extract_header(resume_text) == [
        "Jordan Lee",
        "jordan.lee@email.com | (555) 010-4422 | LinkedIn: linkedin.com/in/jordanlee",
    ]


def test_header_from_pdf_style_lines_stops_at_the_summary():
    text = (
        "Sam Rivera\nBackend Developer\nToronto, ON\nsam@example.com\n416-555-0100\n"
        "Engineer who builds reliable services, with experience in payments and search.\n"
        "SKILLS\nPython\n"
    )
    assert extract_header(text) == [
        "Sam Rivera", "Backend Developer", "Toronto, ON", "sam@example.com", "416-555-0100",
    ]


def test_header_without_contact_details_is_just_the_name():
    assert extract_header("Sam Rivera\nEXPERIENCE\nShop") == ["Sam Rivera"]
