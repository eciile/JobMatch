"""Strict argument and identifier checks before executing a tool."""

import re
from typing import Any

ID_TOOLS = {"get_job_details", "calculate_match"}
NO_ARG_TOOLS = {"get_candidate_profile", "list_saved_jobs", "get_due_followups"}


def explicit_job_ids(prompt: str) -> set[int]:
    # Conservative parser: job 12, offre 12, jobs 12 and 7, etc.
    pattern = r"\b(?:jobs?|offres?|job_id)\s*(?:id\s*)?[:#=]?\s*(\d+(?:\s*(?:,|and\b|et\b)\s*\d+)*)"
    return {
        int(number)
        for group in re.findall(pattern, prompt, re.IGNORECASE)
        for number in re.findall(r"\d+", group)
        if int(number) > 0
    }


def validate_call(name: str, args: Any, known_ids: set[int]) -> str | None:
    if name not in ID_TOOLS | NO_ARG_TOOLS:
        return "Unknown tool."
    if not isinstance(args, dict):
        return "Arguments must be an object."
    if name in NO_ARG_TOOLS:
        return "Unexpected arguments." if args else None
    if (
        set(args) != {"job_id"}
        or type(args["job_id"]) is not int
        or args["job_id"] <= 0
    ):
        return "Expected exactly one positive integer job_id."
    if args["job_id"] not in known_ids:
        return (
            "Ungrounded job identifier. Ask for clarification or discover saved jobs."
        )
    return None
