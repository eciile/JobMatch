"""Deterministic orchestration tests with scripted model responses."""

import asyncio

from app.agents.graph import run_agent
from app.inference.base import LLMProviderError


def call(name, **args):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": name, "arguments": args}}],
    }


def answer(text="Done"):
    return {"role": "assistant", "content": text}


class ScriptedProvider:
    def __init__(self, *responses):
        self.responses = iter(responses)

    async def chat(self, *, messages, tools):
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


class FakeTools:
    def __init__(self):
        self.matched = []

    def get_candidate_profile(self):
        return {"skills": ["Python"]}

    def list_saved_jobs(self):
        return {
            "jobs": [{"job_id": 12, "title": "GenAI Developer"}],
            "truncated": False,
        }

    def get_job_details(self, job_id):
        return {"job_id": job_id}

    def calculate_match(self, job_id):
        self.matched.append(job_id)
        return {"job_id": job_id, "score": 72}

    def get_due_followups(self):
        return {"applications": [], "truncated": False}


def run(responses, prompt, **kwargs):
    tools = FakeTools()
    result = asyncio.run(
        run_agent(ScriptedProvider(*responses), tools, prompt, **kwargs)
    )
    return result, tools


def test_explicit_id():
    result, tools = run(
        [call("calculate_match", job_id=12), answer("72%")],
        "Match job 12",
        required_match=True,
    )
    assert result["status"] == "completed"
    assert tools.matched == [12]


def test_discovery():
    result, tools = run(
        [call("list_saved_jobs"), call("calculate_match", job_id=12), answer("72%")],
        "Find GenAI Developer and match",
        required_match=True,
    )
    assert result["status"] == "completed"
    assert tools.matched == [12]
    assert result["known_ids"] == [12]


def test_hallucinated_id():
    result, tools = run(
        [call("calculate_match", job_id=123), answer("Which job?")],
        "Calculate my match",
    )
    assert not result["trace"][0]["ok"]
    assert tools.matched == []


def test_invalid_argument():
    result, tools = run(
        [call("calculate_match", job_id="12"), answer(), answer()],
        "Match job 12",
        required_match=True,
    )
    assert result["status"] == "match_unverified"
    assert tools.matched == []


def test_unknown_tool():
    result, _ = run([call("delete_job", job_id=12), answer()], "Job 12")
    assert not result["trace"][0]["ok"]


def test_duplicate():
    result, tools = run(
        [
            call("calculate_match", job_id=12),
            call("calculate_match", job_id=12),
            answer(),
        ],
        "Match job 12",
    )
    assert tools.matched == [12]
    assert not result["trace"][1]["ok"]


def test_model_limit():
    result, _ = run([call("get_candidate_profile")] * 5, "My skills")
    assert result["status"] == "limit"
    assert result["model_calls"] == 5


def test_missing_matching_result():
    result, _ = run(
        [answer("Your match is 99%"), answer("Your match is 99%")],
        "Match job 12",
        required_match=True,
    )
    assert result["status"] == "match_unverified"
    assert not result["answer"]


def test_provider_error():
    result, _ = run([LLMProviderError("Offline")], "My skills")
    assert result["status"] == "provider_error"


def test_selected_job():
    result, tools = run(
        [call("calculate_match", job_id=12), answer()],
        "Match this job",
        selected_job_id=12,
        required_match=True,
    )
    assert result["status"] == "completed"
    assert tools.matched == [12]


def test_discovery_correction():
    result, tools = run(
        [
            call("list_saved_jobs"),
            answer("Found it"),
            call("calculate_match", job_id=12),
            answer("72%"),
        ],
        "Find GenAI Developer and match",
        required_match=True,
    )
    assert result["status"] == "completed"
    assert result["corrections"] == 1
    assert tools.matched == [12]


def test_selected_job_correction():
    result, tools = run(
        [answer("Which job?"), call("calculate_match", job_id=12), answer("72%")],
        "Match this job",
        selected_job_id=12,
        required_match=True,
    )
    assert result["status"] == "completed"
    assert tools.matched == [12]


def test_incomplete_comparison():
    result, tools = run(
        [call("calculate_match", job_id=12), answer("72%"), answer("Still 72%")],
        "Compare jobs 12 and 7",
        required_match=True,
    )
    assert result["status"] == "match_unverified"
    assert tools.matched == [12]
    assert result["answer"] == ""
