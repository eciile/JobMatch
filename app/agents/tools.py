"""Read-only business tools for the personal JobMatch assistant."""

from dataclasses import asdict
from datetime import date
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.models import CandidateProfile, Job, JobApplication
from app.schemas import ApplicationStatus, JobMatchResponse
from app.services.application_tracking import assess_possible_ghosting
from app.services.job_matcher import calculate_job_match

MAX_RESULTS = 20
FOLLOWUP_STATUSES = (ApplicationStatus.APPLIED, ApplicationStatus.INTERVIEW)


class ToolError(ValueError):
    """An expected business-tool failure safe to report to the user."""


def _coordinates(
    latitude: float | None, longitude: float | None
) -> tuple[float, float] | None:
    if latitude is None or longitude is None:
        return None
    return latitude, longitude


def _validate_id(value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ToolError("Expected a positive integer job identifier.")


class JobMatchTools:
    """Use a caller-owned session; never commit or change records."""

    def __init__(
        self,
        session: Session,
        *,
        profile_id: int | None = None,
        current_date: date | None = None,
    ) -> None:
        self.session = session
        self.profile_id = profile_id
        self.current_date = current_date

    def _profile(self) -> CandidateProfile:
        if self.profile_id is not None:
            profile = self.session.get(CandidateProfile, self.profile_id)
            if profile is None:
                raise ToolError("Selected candidate profile not found.")
            return profile
        profiles = self.session.scalars(
            select(CandidateProfile).order_by(CandidateProfile.id).limit(2)
        ).all()
        if not profiles:
            raise ToolError("No candidate profile found. Create a profile first.")
        if len(profiles) != 1:
            raise ToolError("Multiple profiles found. Select a profile first.")
        return profiles[0]

    def _job(self, job_id: int) -> Job:
        _validate_id(job_id)
        job = self.session.get(Job, job_id)
        if job is None:
            raise ToolError("Job not found.")
        return job

    def get_candidate_profile(self) -> dict[str, Any]:
        profile = self._profile()
        return {
            "profile_id": profile.id,
            "headline": profile.headline,
            "skills": profile.skills,
            "languages": profile.languages,
            "location": profile.location,
            "preferred_locations": profile.preferred_locations,
            "preferred_employment_types": profile.preferred_employment_types,
            "years_of_experience": profile.years_of_experience,
            "max_commute_distance_km": profile.max_commute_distance_km,
        }

    def list_saved_jobs(self) -> dict[str, Any]:
        jobs = self.session.scalars(
            select(Job).order_by(Job.id.desc()).limit(MAX_RESULTS + 1)
        ).all()
        return {
            "jobs": [
                {
                    "job_id": job.id,
                    "title": job.title,
                    "company": job.company,
                    "location": job.location,
                }
                for job in jobs[:MAX_RESULTS]
            ],
            "truncated": len(jobs) > MAX_RESULTS,
        }

    def get_job_details(self, job_id: int) -> dict[str, Any]:
        job = self._job(job_id)
        return {
            "job_id": job.id,
            "title": job.title,
            "company": job.company,
            "location": job.location,
            "employment_types": job.employment_types,
            "required_skills": job.required_skills,
            "preferred_skills": job.preferred_skills,
            "qualifications": job.qualifications,
            "soft_skills": job.soft_skills,
            "languages": job.languages,
        }

    def calculate_match(self, job_id: int) -> dict[str, Any]:
        job = self._job(job_id)
        profile = self._profile()
        result = calculate_job_match(
            candidate_skills=profile.skills,
            required_skills=job.required_skills,
            preferred_skills=job.preferred_skills,
            job_location=job.location,
            preferred_locations=profile.preferred_locations,
            profile_location=profile.location,
            profile_coordinates=_coordinates(profile.latitude, profile.longitude),
            job_coordinates=_coordinates(job.latitude, job.longitude),
            maximum_commute_distance_km=profile.max_commute_distance_km,
            job_employment_types=job.employment_types,
            preferred_employment_types=profile.preferred_employment_types,
        )
        return JobMatchResponse(
            job_id=job.id, profile_id=profile.id, **asdict(result)
        ).model_dump(mode="json")

    def get_due_followups(self) -> dict[str, Any]:
        """Return explicitly scheduled due follow-ups for applied/interview jobs."""
        today = self.current_date or date.today()
        applications = self.session.scalars(
            select(JobApplication)
            .options(joinedload(JobApplication.job))
            .where(
                JobApplication.status.in_(FOLLOWUP_STATUSES),
                JobApplication.follow_up_at <= today,
            )
            .order_by(JobApplication.follow_up_at, JobApplication.id)
            .limit(MAX_RESULTS + 1)
        ).all()
        items = []
        for application in applications[:MAX_RESULTS]:
            assessment = assess_possible_ghosting(
                status=application.status,
                applied_at=application.applied_at,
                last_employer_response_at=application.last_employer_response_at,
                current_date=today,
            )
            items.append(
                {
                    "job_id": application.job_id,
                    "title": application.job.title,
                    "company": application.job.company,
                    "status": application.status,
                    "follow_up_at": application.follow_up_at.isoformat(),
                    "next_action": application.next_action,
                    **asdict(assessment),
                }
            )
        return {
            "as_of": today.isoformat(),
            "applications": items,
            "truncated": len(applications) > MAX_RESULTS,
        }
