"""Unit checks for Parrotly chat model provider selection."""

import sys
from types import SimpleNamespace

import pytest

from parrotly.generation import providers


def test_ollama_provider(monkeypatch):
    monkeypatch.setattr(providers, "ChatOllama", lambda **kwargs: kwargs)

    result = providers.build_chat_model("ollama", "llama3.1:8b")

    assert result["model"] == "llama3.1:8b"
    assert result["temperature"] == 0


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_api_provider_requires_key(provider):
    with pytest.raises(ValueError, match="API_KEY"):
        providers.build_chat_model(provider, "some-model")


def test_openai_model_selection(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "langchain_openai", SimpleNamespace(ChatOpenAI=lambda **kwargs: kwargs)
    )

    result = providers.build_chat_model("openai", "gpt-5.4-mini", api_key="test-key")

    assert result["model"] == "gpt-5.4-mini"
    assert result["api_key"] == "test-key"


def test_anthropic_model_selection(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "langchain_anthropic", SimpleNamespace(ChatAnthropic=lambda **kwargs: kwargs)
    )

    result = providers.build_chat_model(
        "anthropic", "claude-haiku-5-5", api_key="test-key"
    )

    assert result["model"] == "claude-haiku-5-5"
    assert result["max_tokens"] == 2048


def test_unknown_provider():
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        providers.build_chat_model("other", "unknown")
