"""Unit tests for grounded answer generation and streaming."""

from collections.abc import Callable, Iterator

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from pairrotly.generation.answer import (
    ANSWER_PROMPT,
    _prepare_inputs,
    generate_answer,
    stream_answer,
)


@pytest.fixture
def llm() -> FakeListChatModel:
    """Provide a deterministic chat model."""
    return FakeListChatModel(
        responses=["The process consists of three stages. [1]"]
    )


@pytest.fixture
def history() -> list[BaseMessage]:
    """Provide sample conversation history."""
    return [
        HumanMessage(content="What is data validation?"),
        AIMessage(content="It is a process for checking data quality."),
    ]


def test_generate_answer_returns_model_response(
    llm: FakeListChatModel,
) -> None:
    result = generate_answer(
        query="How many stages does the process have?",
        context="[1]\nThe process consists of three stages.",
        llm=llm,
    )

    assert result == "The process consists of three stages. [1]"


def test_generate_answer_strips_whitespace() -> None:
    llm = FakeListChatModel(
        responses=["  Sample answer. \n"]
    )

    result = generate_answer(
        query="What is the main topic?",
        context="[1]\nSample document content.",
        llm=llm,
    )

    assert result == "Sample answer."


def test_generate_answer_with_chat_history(
    llm: FakeListChatModel,
    history: list[BaseMessage],
) -> None:
    result = generate_answer(
        query="How many stages does it have?",
        context="[1]\nThe process consists of three stages.",
        llm=llm,
        chat_history=history,
    )

    assert result == "The process consists of three stages. [1]"


def test_answer_prompt_includes_chat_history(
    history: list[BaseMessage],
) -> None:
    messages = ANSWER_PROMPT.format_messages(
        query="How many stages does it have?",
        context="[1]\nSample document content.",
        chat_history=history,
    )

    assert messages[1:3] == history
    assert "How many stages does it have?" in messages[-1].content
    assert "Sample document content." in messages[-1].content


def test_answer_prompt_without_chat_history() -> None:
    messages = ANSWER_PROMPT.format_messages(
        query="What is the main topic?",
        context="[1]\nSample document content.",
        chat_history=[],
    )

    assert len(messages) == 2
    assert "What is the main topic?" in messages[-1].content
    assert "Sample document content." in messages[-1].content


def test_prepare_inputs_strips_whitespace(
    history: list[BaseMessage],
) -> None:
    result = _prepare_inputs(
        query="  Sample question? \n",
        context="  Sample context. \n",
        chat_history=history,
    )

    assert result == {
        "query": "Sample question?",
        "context": "Sample context.",
        "chat_history": history,
    }


def test_prepare_inputs_handles_missing_history() -> None:
    result = _prepare_inputs(
        query="Sample question?",
        context="Sample context.",
        chat_history=None,
    )

    assert result["chat_history"] == []


def test_stream_answer_returns_text(
    llm: FakeListChatModel,
) -> None:
    chunks = stream_answer(
        query="How many stages does the process have?",
        context="[1]\nThe process consists of three stages.",
        llm=llm,
    )

    assert "".join(chunks) == (
        "The process consists of three stages. [1]"
    )


def test_stream_answer_with_chat_history(
    llm: FakeListChatModel,
    history: list[BaseMessage],
) -> None:
    chunks = stream_answer(
        query="How many stages does it have?",
        context="[1]\nThe process consists of three stages.",
        llm=llm,
        chat_history=history,
    )

    assert "".join(chunks) == (
        "The process consists of three stages. [1]"
    )


def test_stream_answer_preserves_whitespace() -> None:
    llm = FakeListChatModel(
        responses=["Sample answer.\n\nAdditional information."]
    )

    chunks = stream_answer(
        query="Sample question?",
        context="Sample context.",
        llm=llm,
    )

    assert "".join(chunks) == (
        "Sample answer.\n\nAdditional information."
    )


@pytest.mark.parametrize(
    "generation_function",
    [generate_answer, stream_answer],
)
@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_generation_rejects_empty_query(
    generation_function: Callable[..., str | Iterator[str]],
    query: str,
    llm: FakeListChatModel,
) -> None:
    with pytest.raises(ValueError, match="Query cannot be empty"):
        generation_function(
            query=query,
            context="Sample context.",
            llm=llm,
        )


@pytest.mark.parametrize(
    "generation_function",
    [generate_answer, stream_answer],
)
@pytest.mark.parametrize("context", ["", "   ", "\n\t"])
def test_generation_rejects_empty_context(
    generation_function: Callable[..., str | Iterator[str]],
    context: str,
    llm: FakeListChatModel,
) -> None:
    with pytest.raises(ValueError, match="Context cannot be empty"):
        generation_function(
            query="Sample question?",
            context=context,
            llm=llm,
        )


@pytest.mark.parametrize("response", ["", "   ", "\n\t"])
def test_generate_answer_rejects_empty_model_response(
    response: str,
) -> None:
    llm = FakeListChatModel(responses=[response])

    with pytest.raises(
        ValueError,
        match="Model returned an empty answer",
    ):
        generate_answer(
            query="Sample question?",
            context="Sample context.",
            llm=llm,
        )


@pytest.mark.parametrize("response", ["", "   ", "\n\t"])
def test_stream_answer_rejects_empty_model_response(
    response: str,
) -> None:
    llm = FakeListChatModel(responses=[response])

    with pytest.raises(
        ValueError,
        match="Model returned an empty answer",
    ):
        list(
            stream_answer(
                query="Sample question?",
                context="Sample context.",
                llm=llm,
            )
        )


class FailingChatModel(FakeListChatModel):
    """Simulate a model invocation failure."""

    def _call(self, *args, **kwargs) -> str:
        raise RuntimeError("Model invocation failed")


def test_generate_answer_propagates_model_error() -> None:
    llm = FailingChatModel(responses=["Unused response"])

    with pytest.raises(
        RuntimeError,
        match="Model invocation failed",
    ):
        generate_answer(
            query="Sample question?",
            context="Sample context.",
            llm=llm,
        )


def test_stream_answer_propagates_model_error() -> None:
    llm = FakeListChatModel(
        responses=["Sample response"],
        error_on_chunk_number=2,
    )

    with pytest.raises(Exception) as exc_info:
        list(
            stream_answer(
                query="Sample question?",
                context="Sample context.",
                llm=llm,
            )
        )

    assert type(exc_info.value).__name__ == (
        "FakeListChatModelError"
    )