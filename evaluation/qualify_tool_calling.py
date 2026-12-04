
"""Evaluate native tool selection before integrating an agent framework."""

import json
import time
from urllib.request import Request, urlopen

MODEL = "qwen3:4b-instruct-2507-q4_K_M"
OLLAMA_URL = "http://localhost:11434/api/chat"


def make_tool(name, description, properties):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
        },
    }


TOOLS = [
    make_tool(
        "get_candidate_profile",
        "Retrieve the current candidate's skills and preferences.",
        {},
    ),
    make_tool(
        "get_job_details",
        "Retrieve the details and requirements of a saved job.",
        {
            "job_id": {
                "type": "integer",
                "description": "ID of the saved job",
            }
        },
    ),
    make_tool(
        "calculate_match",
        "Calculate the candidate's match with a saved job.",
        {
            "job_id": {
                "type": "integer",
                "description": "ID of the saved job",
            }
        },
    ),
    make_tool(
        "get_due_followups",
        "Retrieve applications requiring a follow-up.",
        {},
    ),
]

SCENARIOS = [
    ("Show me my skills.", "get_candidate_profile", {}),
    ("What are my job preferences?", "get_candidate_profile", {}),
    ("Show the requirements of job 12.", "get_job_details", {"job_id": 12}),
    ("Retrieve job 7.", "get_job_details", {"job_id": 7}),
    ("Calculate my match for job 12.", "calculate_match", {"job_id": 12}),
    ("Am I a good match for job 3?", "calculate_match", {"job_id": 3}),
    ("Which applications need a follow-up?", "get_due_followups", {}),
    ("Quelles candidatures dois-je relancer ?", "get_due_followups", {}),
    ("Analyse mon adéquation avec l'offre 5.", "calculate_match", {"job_id": 5}),
    ("Hello, how are you?", None, {}),
    ("Calculate my match.", None, {}),
    ("Quelles sont mes compétences ?", "get_candidate_profile", {}),
]

SYSTEM_PROMPT = """
You are a job-search assistant.

Use a tool when the user's request requires application data.
Select the most relevant tool.
Never invent identifiers or candidate information.
If a required identifier is missing, ask for clarification.
For greetings or general conversation, respond without tools.
"""


def call_model(prompt):
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "tools": TOOLS,
        "stream": False,
        "options": {
            "temperature": 0,
            "num_ctx": 4096,
            "num_predict": 256,
            "seed": 42,
        },
        "keep_alive": "5m",
    }

    request = Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )

    start = time.perf_counter()

    with urlopen(request, timeout=120) as response:
        result = json.load(response)

    return result, time.perf_counter() - start


def evaluate():
    passed = 0

    print(f"\nEvaluating model: {MODEL}\n")

    for index, (prompt, expected, arguments) in enumerate(SCENARIOS, 1):
        try:
            result, elapsed = call_model(prompt)
            message = result.get("message", {})
            calls = message.get("tool_calls") or []

            if expected is None:
                success = len(calls) == 0
            else:
                success = (
                    len(calls) == 1
                    and calls[0]["function"]["name"] == expected
                    and calls[0]["function"]["arguments"] == arguments
                    and (
                        "job_id" not in arguments
                        or type(calls[0]["function"]["arguments"]["job_id"])
                        is int
                    )
                )

            passed += int(success)

            print(f"[{index:02d}] {'PASS' if success else 'FAIL'}")
            print(f"  Prompt: {prompt}")
            print(f"  Expected: {expected} {arguments}")
            print(f"  Actual: {json.dumps(calls, ensure_ascii=False)}")
            print(f"  Response: {message.get('content', '')}")
            print(f"  Latency: {elapsed:.2f}s\n")

        except Exception as exc:
            print(f"[{index:02d}] ERROR: {exc}\n")

    total = len(SCENARIOS)
    print(f"Result: {passed}/{total} ({passed / total:.1%})")


if __name__ == "__main__":
    evaluate()
