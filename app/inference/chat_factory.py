import os

from app.config import get_settings
from app.inference.chat_provider import ChatProvider
from app.inference.litellm_chat_provider import LiteLLMChatProvider
from app.inference.ollama_chat_provider import OllamaChatProvider


def create_chat_provider() -> ChatProvider:
    """Create a request-scoped conversational provider."""

    provider = os.getenv("AGENT_PROVIDER", "ollama")

    if provider == "litellm":
        return LiteLLMChatProvider(
            host=os.getenv(
                "GATEWAY_HOST",
                "http://litellm:4000",
            ),
            model=os.getenv(
                "GATEWAY_MODEL",
                "jobmatch-primary",
            ),
            api_key=os.environ["LITELLM_MASTER_KEY"],
            timeout=150,
        )

    if provider == "ollama":
        settings = get_settings()

        return OllamaChatProvider(
            host=settings.ollama_host,
            model=settings.ollama_model,
            timeout=settings.ollama_timeout_seconds,
        )

    raise ValueError(f"Unsupported agent provider: {provider}")
