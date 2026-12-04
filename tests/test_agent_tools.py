"""Database-backed tests for read-only assistant tools."""

from datetime import date

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.agents.tools import JobMatchTools, ToolError
from app.database import Base
from app.models import CandidateProfile, Job, JobApplication


@pytest.fixture
def session():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        db.add(
            CandidateProfile(
                id=1,
                full_name="Synthetic candidate",
                skills=["Python 3", "LLM"],
                location="Lyon",
                preferred_employment_types=["CDI"],
            )
        )
        for job_id in (7, 12, 13, 14):
            url = f"https://example.com/jobs/{job_id}"
            db.add(
                Job(
                    id=job_id,
                    title=f"Job {job_id}",
                    company="ExampleTech",
                    source_url=url,
                    final_url=url,
                    application_url=url,
                    content_sha256="a" * 64,
                    required_skills=["Python", "LangGraph"],
                    location="Lyon",
                    employment_types=["CDI"],
                )
            )
        db.flush()
        for job_id, status, due in (
            (7, "applied", date(2026, 12, 1)),
            (12, "applied", date(2026, 12, 4)),
            (13, "rejected", date(2026, 12, 1)),
            (14, "interview", date(2026, 12, 3)),
        ):
            db.add(
                JobApplication(
                    job_id=job_id,
                    status=status,
                    applied_at=date(2026, 11, 1),
                    follow_up_at=due,
                )
            )
        db.commit()
        yield db
    engine.dispose()


def test_profile(session):
    result = JobMatchTools(session).get_candidate_profile()
    assert result["skills"] == ["Python 3", "LLM"]


def test_jobs(session):
    result = JobMatchTools(session).list_saved_jobs()
    assert [job["job_id"] for job in result["jobs"]] == [14, 13, 12, 7]
    assert not result["truncated"]


def test_details(session):
    result = JobMatchTools(session).get_job_details(12)
    assert result["required_skills"] == ["Python", "LangGraph"]


def test_match(session):
    result = JobMatchTools(session).calculate_match(12)
    assert result["score"] == 62  # (30 + 10 + 10) / 80 * 100, rounded
    assert result["matching_required_skills"] == ["Python"]
    assert result["missing_required_skills"] == ["LangGraph"]


def test_followups(session):
    tools = JobMatchTools(session, current_date=date(2026, 12, 3))
    result = tools.get_due_followups()
    assert [item["job_id"] for item in result["applications"]] == [7, 14]
    assert result["applications"][0]["possibly_ghosted"] is True
    assert result["applications"][1]["possibly_ghosted"] is False


@pytest.mark.parametrize("job_id", [0, -1, True, "12", 1.0, 999])
def test_invalid_job(session, job_id):
    with pytest.raises(ToolError):
        JobMatchTools(session).calculate_match(job_id)


def test_multiple_profiles(session):
    session.add(CandidateProfile(id=2, full_name="Other"))
    session.flush()
    with pytest.raises(ToolError, match="Multiple profiles"):
        JobMatchTools(session).get_candidate_profile()
    result = JobMatchTools(session, profile_id=1).get_candidate_profile()
    assert result["profile_id"] == 1


def test_missing_profile(session):
    with pytest.raises(ToolError, match="not found"):
        JobMatchTools(session, profile_id=999).get_candidate_profile()


def test_read_only(session):
    tools = JobMatchTools(session)
    tools.get_candidate_profile()
    tools.list_saved_jobs()
    tools.get_job_details(12)
    tools.calculate_match(12)
    tools.get_due_followups()
    assert not session.new and not session.dirty and not session.deleted
