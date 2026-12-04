"""Translate the agent's native messages to the OpenAI-compatible gateway."""

import json
from typing import Any

import httpx

from app.inference.base import LLMProviderError


def _wire_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    wire = []
    pending: list[tuple[str, str]] = []
    for message in messages:
        role = message["role"]
        if role == "tool":
            if not pending:
                raise ValueError("Unexpected tool result")
            call_id, name = pending.pop(0)
            if message.get("tool_name") != name:
                raise ValueError("Tool result does not match pending call")
            wire.append(
                {"role": "tool", "tool_call_id": call_id, "content": message["content"]}
            )
            continue
        if pending:
            raise ValueError("Missing tool results")
        item = {"role": role, "content": message.get("content") or ""}
        if role == "assistant" and message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                function = call["function"]
                call_id = call["id"]
                pending.append((call_id, function["name"]))
                calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": function["name"],
                            "arguments": json.dumps(
                                function["arguments"], ensure_ascii=False
                            ),
                        },
                    }
                )
            item["tool_calls"] = calls
        wire.append(item)
    if pending:
        raise ValueError("Missing tool results")
    return wire


class LiteLLMChatProvider:
    """Use a gateway alias without changing LangGraph's provider contract."""

    def __init__(
        self,
        host: str,
        model: str,
        api_key: str,
        timeout: float = 150.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        if not api_key:
            raise ValueError("Gateway API key is required")
        self.host = host.rstrip("/")
        self.model = model
        self._api_key = api_key
        self.timeout = timeout
        self.transport = transport
        self.last_metadata: dict[str, Any] = {}

    async def chat(
        self, *, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        self.last_metadata = {}
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout, transport=self.transport
            ) as client:
                response = await client.post(
                    f"{self.host}/v1/chat/completions",
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    json={
                        "model": self.model,
                        "messages": _wire_messages(messages),
                        "tools": tools,
                        "temperature": 0,
                        "max_tokens": 768,
                        "stream": False,
                    },
                )
                response.raise_for_status()
                data = response.json()
            raw = data["choices"][0]["message"]
            if raw["role"] != "assistant":
                raise ValueError("Invalid assistant role")
            content = raw.get("content") or ""
            if not isinstance(content, str):
                raise TypeError("Invalid assistant content")
            result: dict[str, Any] = {"role": "assistant", "content": content}
            calls = []
            seen = set()
            for call in raw.get("tool_calls") or []:
                function = call["function"]
                call_id = call["id"]
                name = function["name"]
                if (
                    call.get("type") != "function"
                    or not isinstance(call_id, str)
                    or not call_id
                    or call_id in seen
                    or not isinstance(name, str)
                ):
                    raise ValueError("Invalid tool call")
                seen.add(call_id)
                calls.append(
                    {
                        "id": call_id,
                        "function": {
                            "name": name,
                            "arguments": json.loads(function["arguments"]),
                        },
                    }
                )
            if calls:
                result["tool_calls"] = calls
            self.last_metadata = {
                "model": data.get("model"),
                "usage": data.get("usage"),
                **{
                    key: response.headers[key]
                    for key in (
                        "x-litellm-model-id",
                        "x-litellm-model-name",
                        "x-litellm-attempted-fallbacks",
                        "x-litellm-response-duration-ms",
                    )
                    if key in response.headers
                },
            }
            return result
        except (
            httpx.HTTPError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            AttributeError,
        ) as exc:
            raise LLMProviderError("Gateway conversational inference failed.") from exc
