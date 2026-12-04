"""Bounded LangGraph orchestration using existing read-only business tools."""

import json
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.agents.prompts import SYSTEM_PROMPT, TOOLS
from app.agents.state import AgentState
from app.agents.tools import JobMatchTools, ToolError
from app.agents.validation import explicit_job_ids, validate_call
from app.inference.base import LLMProviderError
from app.inference.chat_provider import ChatProvider

MAX_MODEL_CALLS = 5
MAX_TOOL_CALLS = 8


def build_graph(provider: ChatProvider, tools: JobMatchTools):
    handlers = {
        name: getattr(tools, name)
        for name in (
            "get_candidate_profile",
            "list_saved_jobs",
            "get_job_details",
            "calculate_match",
            "get_due_followups",
        )
    }

    async def model_node(state: AgentState) -> dict[str, Any]:
        if state["model_calls"] >= MAX_MODEL_CALLS:
            return {"status": "limit", "answer": ""}
        try:
            message = await provider.chat(messages=state["messages"], tools=TOOLS)
        except LLMProviderError:
            return {
                "status": "provider_error",
                "answer": "",
                "model_calls": state["model_calls"] + 1,
            }
        return {
            "messages": [*state["messages"], message],
            "model_calls": state["model_calls"] + 1,
        }

    def route_model(state: AgentState) -> str:
        if state["status"] != "running":
            return END
        return "tools" if state["messages"][-1].get("tool_calls") else "finish"

    async def tool_node(state: AgentState) -> dict[str, Any]:
        messages = list(state["messages"])
        trace = list(state["trace"])
        known = set(state["known_ids"])
        calls = messages[-1]["tool_calls"]
        if not isinstance(calls, list) or len(trace) + len(calls) > MAX_TOOL_CALLS:
            return {"status": "limit", "answer": ""}
        for call in calls:
            function = call.get("function", {}) if isinstance(call, dict) else {}
            if not isinstance(function, dict):
                function = {}
            name = function.get("name", "")
            args = function.get("arguments")
            error = (
                validate_call(name, args, known)
                if isinstance(name, str)
                else "Invalid tool name."
            )
            if not error and any(
                t["tool"] == name and t["arguments"] == args and t["ok"] for t in trace
            ):
                error = "Duplicate successful call."
            if error:
                result = {"error": error}
            else:
                try:
                    result = handlers[name](**args)
                except ToolError as exc:
                    error = str(exc)
                    result = {"error": error}
            if not error and name in {"list_saved_jobs", "get_due_followups"}:
                key = "jobs" if name == "list_saved_jobs" else "applications"
                known.update(item["job_id"] for item in result[key])
            trace.append(
                {"tool": name, "arguments": args, "ok": not error, "result": result}
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_name": str(name),
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )
        return {"messages": messages, "trace": trace, "known_ids": sorted(known)}

    def route_tools(state: AgentState) -> str:
        return "model" if state["status"] == "running" else END

    def finish(state: AgentState) -> dict[str, Any]:
        answer = state["messages"][-1].get("content") or ""
        matched = {
            t["arguments"]["job_id"]
            for t in state["trace"]
            if t["ok"] and t["tool"] == "calculate_match"
        }
        missing = set(state["required_job_ids"]) - matched
        if state["required_match"] and (not matched or missing):
            if (
                state["corrections"] < 1
                and state["model_calls"] < MAX_MODEL_CALLS
                and len(state["trace"]) < MAX_TOOL_CALLS
            ):
                instruction = (
                    "Workflow validation: the requested matching task is incomplete. "
                    "Use calculate_match before answering. "
                    f"Missing explicitly requested job IDs: {sorted(missing)}. "
                    "For a named job, identify it from the saved job results; "
                    "if ambiguous, ask for clarification instead of choosing arbitrarily. "
                    "Never invent an ID or score."
                )
                return {
                    "messages": [
                        *state["messages"],
                        {"role": "user", "content": instruction},
                    ],
                    "corrections": state["corrections"] + 1,
                }
            return {"status": "match_unverified", "answer": ""}
        if not isinstance(answer, str) or not answer.strip():
            return {"status": "empty_response", "answer": ""}
        return {"status": "completed", "answer": answer}

    def route_finish(state: AgentState) -> str:
        return "model" if state["status"] == "running" else END

    graph = StateGraph(AgentState)
    graph.add_node("model", model_node)
    graph.add_node("tools", tool_node)
    graph.add_node("finish", finish)
    graph.add_edge(START, "model")
    graph.add_conditional_edges(
        "model", route_model, {"tools": "tools", "finish": "finish", END: END}
    )
    graph.add_conditional_edges("tools", route_tools, {"model": "model", END: END})
    graph.add_conditional_edges("finish", route_finish, {"model": "model", END: END})
    return graph.compile()


async def run_agent(
    provider: ChatProvider,
    tools: JobMatchTools,
    prompt: str,
    *,
    selected_job_id: int | None = None,
    required_match: bool = False,
) -> AgentState:
    known = explicit_job_ids(prompt)
    explicit = set(known)
    if selected_job_id is not None:
        if type(selected_job_id) is not int or selected_job_id <= 0:
            raise ValueError("Invalid selected job ID.")
        known.add(selected_job_id)
    context = f"Explicitly referenced job IDs: {sorted(known)}."
    if selected_job_id is not None:
        context += f" Current selected job: {selected_job_id}. Resolve references to this job using this ID."
    required_ids = explicit or (
        {selected_job_id} if selected_job_id is not None else set()
    )
    initial: AgentState = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT + "\n" + context},
            {"role": "user", "content": prompt},
        ],
        "known_ids": sorted(known),
        "required_match": required_match,
        "required_job_ids": sorted(required_ids),
        "corrections": 0,
        "trace": [],
        "model_calls": 0,
        "status": "running",
        "answer": "",
    }
    return await build_graph(provider, tools).ainvoke(
        initial, config={"recursion_limit": 20}
    )
