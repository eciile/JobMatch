"""Native Ollama tool-calling adapter."""

from typing import Any

import httpx

from app.inference.base import LLMProviderError


class OllamaChatProvider:
    def __init__(self, host: str, model: str, timeout: float = 120.0):
        self.host = host.rstrip("/")
        self.model = model
        self.timeout = timeout

    async def chat(
        self, *, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    f"{self.host}/api/chat",
                    json={
                        "model": self.model,
                        "messages": messages,
                        "tools": tools,
                        "stream": False,
                        "options": {
                            "temperature": 0,
                            "num_ctx": 8192,
                            "num_predict": 768,
                            "seed": 42,
                        },
                        "keep_alive": "5m",
                    },
                )
                response.raise_for_status()
                message = response.json()["message"]
            if not isinstance(message, dict) or message.get("role") != "assistant":
                raise ValueError("Invalid assistant message")
            return message
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            raise LLMProviderError("Conversational inference failed.") from exc
