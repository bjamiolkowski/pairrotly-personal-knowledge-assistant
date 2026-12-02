"""Construct chat models for supported language model providers."""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama

from pairrotly.config import (
    ANTHROPIC_MAX_TOKENS,
    MAX_GENERATION_TOKENS,
    OLLAMA_BASE_URL,
    OLLAMA_CHAT_TEMPERATURE,
)


def build_chat_model(
    provider: str,
    model: str,
    *,
    api_key: str | None = None,
) -> BaseChatModel:
    """Return a configured chat model for the selected provider."""
    provider = provider.strip().casefold()
    model = model.strip()

    if not provider:
        raise ValueError("Provider name cannot be empty.")

    if not model:
        raise ValueError("Model name cannot be empty.")

    if provider == "ollama":
        return ChatOllama(
            model=model,
            base_url=OLLAMA_BASE_URL,
            temperature=OLLAMA_CHAT_TEMPERATURE,
            num_predict=MAX_GENERATION_TOKENS,
        )

    if provider == "openai":
        if not api_key or not api_key.strip():
            raise ValueError(
                "OPENAI_API_KEY is required for OpenAI models."
            )

        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model,
            api_key=api_key.strip(),
            max_tokens=MAX_GENERATION_TOKENS,
        )

    if provider == "anthropic":
        if not api_key or not api_key.strip():
            raise ValueError(
                "ANTHROPIC_API_KEY is required for Claude models."
            )

        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=model,
            api_key=api_key.strip(),
            max_tokens=min(
                ANTHROPIC_MAX_TOKENS,
                MAX_GENERATION_TOKENS,
            ),
        )

    raise ValueError(f"Unsupported LLM provider: {provider}")