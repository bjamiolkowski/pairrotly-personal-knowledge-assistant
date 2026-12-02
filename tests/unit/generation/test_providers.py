"""Unit tests for chat model provider selection."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pairrotly.config import (
    ANTHROPIC_MAX_TOKENS,
    MAX_GENERATION_TOKENS,
    OLLAMA_BASE_URL,
    OLLAMA_CHAT_TEMPERATURE,
)
from pairrotly.generation import providers


def test_ollama_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_constructor = Mock()

    monkeypatch.setattr(
        providers,
        "ChatOllama",
        mock_constructor,
    )

    result = providers.build_chat_model(
        provider="ollama",
        model="test-model",
    )

    assert result is mock_constructor.return_value

    mock_constructor.assert_called_once_with(
        model="test-model",
        base_url=OLLAMA_BASE_URL,
        temperature=OLLAMA_CHAT_TEMPERATURE,
        num_predict=MAX_GENERATION_TOKENS,
    )


def test_build_chat_model_normalizes_provider_and_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_constructor = Mock()

    monkeypatch.setattr(
        providers,
        "ChatOllama",
        mock_constructor,
    )

    providers.build_chat_model(
        provider="  OLLAMA  ",
        model="  test-model  ",
    )

    mock_constructor.assert_called_once_with(
        model="test-model",
        base_url=OLLAMA_BASE_URL,
        temperature=OLLAMA_CHAT_TEMPERATURE,
        num_predict=MAX_GENERATION_TOKENS,
    )


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("api_key", [None, "", "   "])
def test_api_provider_requires_key(
    provider: str,
    api_key: str | None,
) -> None:
    with pytest.raises(ValueError, match="API_KEY"):
        providers.build_chat_model(
            provider=provider,
            model="test-model",
            api_key=api_key,
        )


def test_openai_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_constructor = Mock()

    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        SimpleNamespace(ChatOpenAI=mock_constructor),
    )

    result = providers.build_chat_model(
        provider="openai",
        model="test-model",
        api_key="  test-key  ",
    )

    assert result is mock_constructor.return_value

    mock_constructor.assert_called_once_with(
        model="test-model",
        api_key="test-key",
        max_tokens=MAX_GENERATION_TOKENS,
    )


def test_anthropic_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_constructor = Mock()

    monkeypatch.setitem(
        sys.modules,
        "langchain_anthropic",
        SimpleNamespace(ChatAnthropic=mock_constructor),
    )

    result = providers.build_chat_model(
        provider="anthropic",
        model="test-model",
        api_key="  test-key  ",
    )

    assert result is mock_constructor.return_value

    mock_constructor.assert_called_once_with(
        model="test-model",
        api_key="test-key",
        max_tokens=min(
            ANTHROPIC_MAX_TOKENS,
            MAX_GENERATION_TOKENS,
        ),
    )


@pytest.mark.parametrize("provider", ["", "   ", "\n\t"])
def test_build_chat_model_rejects_empty_provider(
    provider: str,
) -> None:
    with pytest.raises(
        ValueError,
        match="Provider name cannot be empty",
    ):
        providers.build_chat_model(
            provider=provider,
            model="test-model",
        )


@pytest.mark.parametrize("model", ["", "   ", "\n\t"])
def test_build_chat_model_rejects_empty_model(
    model: str,
) -> None:
    with pytest.raises(
        ValueError,
        match="Model name cannot be empty",
    ):
        providers.build_chat_model(
            provider="ollama",
            model=model,
        )


def test_build_chat_model_rejects_unsupported_provider() -> None:
    with pytest.raises(
        ValueError,
        match="Unsupported LLM provider",
    ):
        providers.build_chat_model(
            provider="unsupported",
            model="test-model",
        )