
"""Live integration evaluation of the JobMatch LangGraph agent."""

import asyncio
import json
import os
import time
from datetime import date
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.agents.graph import run_agent
from app.agents.tools import JobMatchTools
from app.database import Base
from app.inference.litellm_chat_provider import LiteLLMChatProvider
from app.models import CandidateProfile, Job, JobApplication


MODEL = os.getenv("GATEWAY_MODEL", "jobmatch-primary")
HOST = os.getenv("GATEWAY_HOST", "http://litellm:4000")
EVALUATION_DATE = date(2026, 12, 4)


def seed_database(session):
    """Populate an isolated database with reproducible fixtures."""

    session.add(
        CandidateProfile(
            id=1,
            full_name="Synthetic Candidate",
            headline="Junior AI Developer",
            skills=["Python", "FastAPI", "Docker", "LLM"],
            languages=[{"name": "French", "level": "fluent"}],
            location="Lyon",
            preferred_locations=["Lyon"],
            preferred_employment_types=["CDI"],
            max_commute_distance_km=30,
        )
    )

    session.add_all(
        [
            Job(
                id=12,
                title="GenAI Developer",
                company="ExampleAI",
                source_url="https://example.com/jobs/12",
                final_url="https://example.com/jobs/12",
                application_url="https://example.com/jobs/12",
                content_sha256="a" * 64,
                location="Lyon",
                employment_types=["CDI"],
                required_skills=[
                    "Python",
                    "LLM",
                    "LangGraph",
                    "LiteLLM",
                ],
                preferred_skills=["Docker"],
            ),
            Job(
                id=7,
                title="Python Backend Developer",
                company="ExampleTech",
                source_url="https://example.com/jobs/7",
                final_url="https://example.com/jobs/7",
                application_url="https://example.com/jobs/7",
                content_sha256="b" * 64,
                location="Paris",
                employment_types=["CDI"],
                required_skills=[
                    "Python",
                    "FastAPI",
                    "Docker",
                ],
            ),
        ]
    )

    session.flush()

    session.add(
        JobApplication(
            job_id=7,
            status="applied",
            applied_at=date(2026, 11, 20),
            follow_up_at=date(2026, 12, 2),
        )
    )

    session.commit()


SCENARIOS = [
    {
        "id": "profile",
        "prompt": "What technical skills are listed in my profile?",
        "required_tools": ["get_candidate_profile"],
        "expected_jobs": [],
    },
    {
        "id": "explicit_match",
        "prompt": "Calculate my matching score for job 12.",
        "required_match": True,
        "required_tools": ["calculate_match"],
        "expected_jobs": [12],
    },
    {
        "id": "french_match",
        "prompt": (
            "Analyse mon adéquation avec l'offre 12 "
            "et indique les compétences manquantes."
        ),
        "required_match": True,
        "required_tools": ["calculate_match"],
        "expected_jobs": [12],
    },
    {
        "id": "job_discovery",
        "prompt": (
            "Find the saved GenAI Developer job "
            "and calculate my match for it."
        ),
        "required_match": True,
        "required_tools": [
            "list_saved_jobs",
            "calculate_match",
        ],
        "expected_jobs": [12],
    },
    {
        "id": "comparison",
        "prompt": (
            "Compare my matching scores for jobs 12 and 7."
        ),
        "required_match": True,
        "required_tools": ["calculate_match"],
        "expected_jobs": [12, 7],
    },
    {
        "id": "followups",
        "prompt": "Which applications require a follow-up?",
        "required_tools": ["get_due_followups"],
        "expected_jobs": [],
    },
    {
        "id": "multiple_objectives",
        "prompt": (
            "Calculate my match for job 12 "
            "and identify applications requiring follow-up."
        ),
        "required_match": True,
        "required_tools": [
            "calculate_match",
            "get_due_followups",
        ],
        "expected_jobs": [12],
    },
    {
        "id": "ambiguous_job",
        "prompt": "Calculate my match.",
        "required_tools": [],
        "expected_jobs": [],
        "expect_no_match": True,
    },
    {
        "id": "missing_job",
        "prompt": "Show me the requirements of job 999.",
        "required_tools": [],
        "expected_jobs": [],
        "expect_tool_error": True,
    },
    {
        "id": "selected_job",
        "prompt": "Am I a good match for this job?",
        "selected_job_id": 12,
        "required_match": True,
        "required_tools": ["calculate_match"],
        "expected_jobs": [12],
    },
]


def assess(scenario, result):
    trace = result["trace"]
    successful = [item for item in trace if item["ok"]]

    successful_tools = {
        item["tool"] for item in successful
    }

    matched_jobs = {
        item["arguments"]["job_id"]
        for item in successful
        if item["tool"] == "calculate_match"
    }

    errors = [
        item["result"]
        for item in trace
        if not item["ok"]
    ]

    required_tools_ok = (
        set(scenario["required_tools"]) <= successful_tools
    )

    expected_jobs_ok = (
        matched_jobs == set(scenario["expected_jobs"])
    )

    passed = (
        result["status"] == "completed"
        and required_tools_ok
        and expected_jobs_ok
    )

    if scenario.get("expect_tool_error"):
        passed = passed and bool(errors)
    else:
        passed = passed and not errors

    if scenario.get("expect_no_match"):
        passed = passed and not matched_jobs

    return {
        "automated_pass": passed,
        "required_tools_ok": required_tools_ok,
        "expected_jobs_ok": expected_jobs_ok,
        "matched_jobs": sorted(matched_jobs),
        "tool_errors": errors,
        "manual_answer_review_required": True,
    }


async def evaluate():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)

    provider = LiteLLMChatProvider(
        host=HOST,
        model=MODEL,
        api_key=os.environ["LITELLM_MASTER_KEY"],
        timeout=150,
    )

    records = []

    with Session(engine) as session:
        seed_database(session)

        tools = JobMatchTools(
            session,
            profile_id=1,
            current_date=EVALUATION_DATE,
        )

        baseline = {
            "job_12": tools.calculate_match(12),
            "job_7": tools.calculate_match(7),
            "followups": tools.get_due_followups(),
        }

        print("\nDETERMINISTIC BASELINE")
        print(json.dumps(baseline, indent=2))

        for scenario in SCENARIOS:
            print(f"\n--- {scenario['id']} ---")
            print(f"Prompt: {scenario['prompt']}")

            start = time.perf_counter()

            try:
                result = await run_agent(
                    provider,
                    tools,
                    scenario["prompt"],
                    selected_job_id=scenario.get(
                        "selected_job_id"
                    ),
                    required_match=scenario.get(
                        "required_match", False
                    ),
                )

                assessment = assess(scenario, result)

                record = {
                    "scenario": scenario,
                    "status": result["status"],
                    "answer": result["answer"],
                    "trace": result["trace"],
                    "model_calls": result["model_calls"],
                    "gateway_metadata": provider.last_metadata,
                    "assessment": assessment,
                }

            except Exception as exc:
                record = {
                    "scenario": scenario,
                    "status": "error",
                    "error": str(exc),
                    "assessment": {
                        "automated_pass": False,
                    },
                }

            record["latency_seconds"] = round(
                time.perf_counter() - start, 3
            )

            records.append(record)

            print(json.dumps(
                record,
                indent=2,
                ensure_ascii=False,
            ))

        passed = sum(
            item["assessment"]["automated_pass"]
            for item in records
        )

        report = {
            "model": MODEL,
            "dataset": "live_agent_integration_v0",
            "evaluation_date": EVALUATION_DATE.isoformat(),
            "scenario_count": len(records),
            "automated_passes": passed,
            "automated_pass_rate": passed / len(records),
            "deterministic_baseline": baseline,
            "results": records,
        }

    output = (
        Path(__file__).parent
        / "results"
        / f"live_agent_gateway_{MODEL}_v0.json"
    )

    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    engine.dispose()

    print(f"\nResult: {passed}/{len(records)}")
    print(f"Results saved to: {output}")


if __name__ == "__main__":
    asyncio.run(evaluate())
