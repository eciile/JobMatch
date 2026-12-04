"""Per-request graph state; no shared mutable conversation state."""

from typing import Any, TypedDict


class AgentState(TypedDict):
    messages: list[dict[str, Any]]
    known_ids: list[int]
    required_match: bool
    required_job_ids: list[int]
    corrections: int
    trace: list[dict[str, Any]]
    model_calls: int
    status: str
    answer: str
