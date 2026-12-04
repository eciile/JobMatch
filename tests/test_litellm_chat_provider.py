import asyncio
import json

import httpx
import pytest

from app.inference.base import LLMProviderError
from app.inference.litellm_chat_provider import LiteLLMChatProvider


def test_tool_roundtrip():
    requests = []

    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        assert request.headers["authorization"] == "Bearer test-key"
        if len(requests) == 1:
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call-{i}",
                        "type": "function",
                        "function": {
                            "name": "calculate_match",
                            "arguments": json.dumps({"job_id": i}),
                        },
                    }
                    for i in (12, 7)
                ],
            }
        else:
            assert payload["messages"][-2]["tool_call_id"] == "call-12"
            assert payload["messages"][-1]["tool_call_id"] == "call-7"
            assert json.loads(
                payload["messages"][1]["tool_calls"][0]["function"]["arguments"]
            ) == {"job_id": 12}
            message = {"role": "assistant", "content": "Done"}
        return httpx.Response(
            200,
            json={"choices": [{"message": message}]},
            headers={"x-litellm-model-id": "qwen25-fallback"},
        )

    async def run():
        provider = LiteLLMChatProvider(
            "http://gateway",
            "primary",
            "test-key",
            transport=httpx.MockTransport(handler),
        )
        messages = [{"role": "user", "content": "Compare jobs"}]
        reply = await provider.chat(messages=messages, tools=[])
        assert reply["tool_calls"][0]["function"]["arguments"] == {"job_id": 12}
        messages.append(reply)
        messages.extend(
            {"role": "tool", "tool_name": "calculate_match", "content": "{}"}
            for _ in range(2)
        )
        final = await provider.chat(messages=messages, tools=[])
        assert final["content"] == "Done"
        assert provider.last_metadata["x-litellm-model-id"] == "qwen25-fallback"

    asyncio.run(run())


@pytest.mark.parametrize(
    "status,body",
    [
        (503, {}),
        (200, {}),
        (200, {"choices": []}),
        (
            200,
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "a",
                                    "type": "function",
                                    "function": {
                                        "name": "calculate_match",
                                        "arguments": "broken",
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
        ),
    ],
)
def test_invalid_response(status, body):
    provider = LiteLLMChatProvider(
        "http://gateway",
        "primary",
        "key",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(status, json=body)
        ),
    )
    with pytest.raises(LLMProviderError):
        asyncio.run(provider.chat(messages=[], tools=[]))
