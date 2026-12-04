"""Conversational inference contract, separate from structured extraction."""

from typing import Any, Protocol


class ChatProvider(Protocol):
    async def chat(
        self, *, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Return a native assistant message with optional tool calls."""
        ...
