"""Construct chat LLMs for the selected Parrotly provider.

Embedding and retrieval models are configured separately from chat LLMs.
"""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama

from src.config import OLLAMA_BASE_URL


def build_chat_model(
    provider: str,
    model: str,
    *,
    api_key: str | None = None,
) -> BaseChatModel:
    """Return a LangChain chat model for a supported provider."""
    if provider == "ollama":
        return ChatOllama(model=model, base_url=OLLAMA_BASE_URL, temperature=0)

    if provider == "openai":
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAI models.")
        from langchain_openai import ChatOpenAI

        # Recent GPT models can restrict temperature settings: use defaults.
        return ChatOpenAI(model=model, api_key=api_key)

    if provider == "anthropic":
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is required for Claude models.")
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model, api_key=api_key, max_tokens=2048)

    raise ValueError(f"Unsupported LLM provider: {provider}")
