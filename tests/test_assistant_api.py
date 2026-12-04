"""Integration tests for the read-only JobMatch assistant."""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.database import Base, get_session
from app.inference.base import LLMProviderError
from app.inference.chat_factory import create_chat_provider
from app.main import app
from app.models import CandidateProfile, Job


def tool_call(name, **arguments):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "function": {
                    "name": name,
                    "arguments": arguments,
                }
            }
        ],
    }


def answer(content):
    return {
        "role": "assistant",
        "content": content,
    }


class ScriptedProvider:
    """Return deterministic model responses without network calls."""

    def __init__(self, *responses):
        self.responses = iter(responses)

    async def chat(self, *, messages, tools):
        response = next(self.responses)

        if isinstance(response, Exception):
            raise response

        return response


@pytest.fixture
def engine():
    db_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(db_engine)

    with Session(db_engine) as session:
        session.add(
            CandidateProfile(
                id=1,
                full_name="Synthetic candidate",
                skills=["Python", "LLM"],
                location="Lyon",
                preferred_employment_types=["CDI"],
            )
        )

        session.add(
            Job(
                id=12,
                title="GenAI Developer",
                company="ExampleAI",
                source_url="https://example.com/job/12",
                final_url="https://example.com/job/12",
                application_url="https://example.com/job/12",
                content_sha256="a" * 64,
                required_skills=["Python", "LangGraph"],
                location="Lyon",
                employment_types=["CDI"],
            )
        )

        session.commit()

    yield db_engine

    db_engine.dispose()


@pytest.fixture
def client(engine):
    def override_session():
        with Session(engine) as session:
            yield session

    previous_overrides = app.dependency_overrides.copy()

    app.dependency_overrides[get_session] = override_session

    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous_overrides)


def configure_provider(*responses):
    provider = ScriptedProvider(*responses)

    app.dependency_overrides[create_chat_provider] = lambda: provider


def test_list_saved_jobs(client):
    configure_provider(
        tool_call("list_saved_jobs"),
        answer("You have one saved job."),
    )

    response = client.post(
        "/assistant/chat",
        json={"message": "List my saved jobs."},
    )

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "completed"
    assert result["model_calls"] == 2
    assert result["answer"] == "You have one saved job."
    assert result["matches"] == []

    jobs = result["tool_results"][0]["result"]["jobs"]

    assert len(jobs) == 1
    assert jobs[0]["job_id"] == 12


def test_authoritative_matching(client):
    configure_provider(
        tool_call("calculate_match", job_id=12),
        answer("Your matching analysis is available."),
    )

    response = client.post(
        "/assistant/chat",
        json={
            "message": "Calculate my match for job 12.",
            "profile_id": 1,
            "required_match": True,
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "completed"
    assert len(result["matches"]) == 1

    match = result["matches"][0]

    assert match["job_id"] == 12
    assert match["score"] == 62
    assert match["missing_required_skills"] == ["LangGraph"]


def test_partial_results_on_execution_limit(client):
    configure_provider(
        tool_call("calculate_match", job_id=12),
        tool_call("calculate_match", job_id=12),
        tool_call("calculate_match", job_id=12),
        tool_call("calculate_match", job_id=12),
        tool_call("calculate_match", job_id=12),
    )

    response = client.post(
        "/assistant/chat",
        json={
            "message": "Am I a good match for this job?",
            "selected_job_id": 12,
            "required_match": True,
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "limit"
    assert result["answer"] is None
    assert result["model_calls"] == 5
    assert result["message"] is not None
    assert len(result["matches"]) == 1
    assert result["matches"][0]["score"] == 62


def test_provider_failure(client):
    configure_provider(
        LLMProviderError("Provider unavailable"),
    )

    response = client.post(
        "/assistant/chat",
        json={"message": "List my saved jobs."},
    )

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "provider_error"
    assert result["answer"] is None
    assert result["matches"] == []


@pytest.mark.parametrize(
    "payload",
    [
        {"message": ""},
        {"message": "   "},
        {"message": "Match this job", "selected_job_id": 0},
        {"message": "Match this job", "selected_job_id": -1},
        {"message": "Match this job", "selected_job_id": "12"},
        {"message": "Match this job", "selected_job_id": True},
        {"message": "My profile", "profile_id": 0},
        {"message": "My profile", "profile_id": -1},
    ],
)
def test_invalid_request(client, payload):
    configure_provider()

    response = client.post(
        "/assistant/chat",
        json=payload,
    )

    assert response.status_code == 422


def test_read_only_execution(client, engine):
    configure_provider(
        tool_call("calculate_match", job_id=12),
        answer("Matching completed."),
    )

    def snapshot():
        with engine.connect() as connection:
            return {
                table.name: [
                    dict(row) for row in connection.execute(table.select()).mappings()
                ]
                for table in Base.metadata.sorted_tables
            }

    before = snapshot()

    response = client.post(
        "/assistant/chat",
        json={
            "message": "Calculate my match for job 12.",
            "required_match": True,
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "completed"

    assert snapshot() == before


def test_unknown_job_identifier_blocked(client):
    configure_provider(
        tool_call("calculate_match", job_id=999),
        answer("Please specify a job."),
    )

    response = client.post(
        "/assistant/chat",
        json={"message": "Calculate my match."},
    )

    assert response.status_code == 200

    result = response.json()

    assert result["matches"] == []
    assert result["tool_results"] == []


def test_unverified_match(client):
    configure_provider(
        answer("Your matching score is 99%."),
        answer("Your matching score is 99%."),
    )

    response = client.post(
        "/assistant/chat",
        json={
            "message": "Calculate my match for job 12.",
            "required_match": True,
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "match_unverified"
    assert result["answer"] is None
    assert result["matches"] == []
