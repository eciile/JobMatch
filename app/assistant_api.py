from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.agents.graph import run_agent
from app.agents.tools import JobMatchTools
from app.database import get_session
from app.inference.chat_factory import create_chat_provider
from app.inference.chat_provider import ChatProvider

router = APIRouter(
    prefix="/assistant",
    tags=["Assistant"],
)


class AssistantRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    profile_id: int | None = Field(default=None, gt=0, strict=True)
    selected_job_id: int | None = Field(default=None, gt=0, strict=True)
    required_match: bool = False


class AssistantResponse(BaseModel):
    status: str
    answer: str | None
    message: str | None = None
    model_calls: int
    matches: list[dict[str, Any]]
    tool_results: list[dict[str, Any]]


@router.post("/chat", response_model=AssistantResponse)
async def assistant_chat(
    request: AssistantRequest,
    session: Annotated[Session, Depends(get_session)],
    provider: Annotated[ChatProvider, Depends(create_chat_provider)],
) -> AssistantResponse:
    """Execute the read-only JobMatch assistant."""

    prompt = request.message.strip()

    if not prompt:
        raise HTTPException(
            status_code=422,
            detail="Message must not be empty.",
        )

    tools = JobMatchTools(
        session,
        profile_id=request.profile_id,
    )

    result = await run_agent(
        provider,
        tools,
        prompt,
        selected_job_id=request.selected_job_id,
        required_match=request.required_match,
    )

    successful_results = [item for item in result["trace"] if item["ok"]]

    matches = [
        item["result"]
        for item in successful_results
        if item["tool"] == "calculate_match"
    ]

    messages = {
        "limit": ("Execution limit reached. Partial results may be available."),
        "provider_error": "Inference provider unavailable.",
        "match_unverified": ("The requested matching operation could not be verified."),
        "empty_response": "No generated answer was available.",
    }

    return AssistantResponse(
        status=result["status"],
        answer=result["answer"] or None,
        message=messages.get(result["status"]),
        model_calls=result["model_calls"],
        matches=matches,
        tool_results=successful_results,
    )
