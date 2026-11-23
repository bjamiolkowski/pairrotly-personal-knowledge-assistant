"""Unit tests for grounded answer generation and streaming."""

import pytest

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage

from parrotly.generation.answer import (
    ANSWER_PROMPT,
    generate_answer,
    stream_answer,
)


@pytest.fixture
def llm():
    """Create a deterministic chat model."""
    return FakeListChatModel(
        responses=["Apple reported revenue of $383.3 billion. [1]"]
    )


@pytest.fixture
def history():
    """Create sample conversation history."""
    return [
        HumanMessage(content="What was Apple's revenue in 2022?"),
        AIMessage(content="Apple reported revenue of $394.3 billion."),
    ]


def test_generate_answer_returns_model_response(llm):
    result = generate_answer(
        query="What was Apple's revenue in 2023?",
        context="[1]\nApple reported revenue of $383.3 billion.",
        llm=llm,
    )

    assert result == "Apple reported revenue of $383.3 billion. [1]"


def test_generate_answer_strips_whitespace():
    llm = FakeListChatModel(responses=["  Sample answer. \n"])

    result = generate_answer(
        query="What is the answer?",
        context="[1]\nSample document.",
        llm=llm,
    )

    assert result == "Sample answer."


def test_generate_answer_with_chat_history(llm, history):
    result = generate_answer(
        query="And in 2023?",
        context="[1]\nApple reported revenue of $383.3 billion.",
        llm=llm,
        chat_history=history,
    )

    assert result == "Apple reported revenue of $383.3 billion. [1]"


def test_answer_prompt_includes_chat_history(history):
    messages = ANSWER_PROMPT.format_messages(
        query="And in 2023?",
        context="[1]\nApple revenue data.",
        chat_history=history,
    )

    assert messages[1:3] == history
    assert "And in 2023?" in messages[-1].content
    assert "Apple revenue data." in messages[-1].content


def test_answer_prompt_without_chat_history():
    messages = ANSWER_PROMPT.format_messages(
        query="What is EBITDA?",
        context="[1]\nEBITDA definition.",
        chat_history=[],
    )

    assert len(messages) == 2
    assert "What is EBITDA?" in messages[-1].content
    assert "EBITDA definition." in messages[-1].content


def test_stream_answer_returns_text(llm):
    chunks = stream_answer(
        query="What was Apple's revenue?",
        context="[1]\nApple revenue data.",
        llm=llm,
    )

    result = "".join(chunks)

    assert result == "Apple reported revenue of $383.3 billion. [1]"


def test_stream_answer_with_chat_history(llm, history):
    chunks = stream_answer(
        query="And in 2023?",
        context="[1]\nApple revenue data.",
        llm=llm,
        chat_history=history,
    )

    assert "".join(chunks) == (
        "Apple reported revenue of $383.3 billion. [1]"
    )


@pytest.mark.parametrize(
    "generation_function",
    [generate_answer, stream_answer],
)
@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_generation_rejects_empty_query(
    generation_function, query, llm
):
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
    generation_function, context, llm
):
    with pytest.raises(ValueError, match="Context cannot be empty"):
        generation_function(
            query="Sample question?",
            context=context,
            llm=llm,
        )


def test_generate_answer_rejects_empty_model_response():
    llm = FakeListChatModel(responses=["   "])

    with pytest.raises(
        ValueError,
        match="Model returned an empty answer",
    ):
        generate_answer(
            query="What is EBITDA?",
            context="[1]\nEBITDA definition.",
            llm=llm,
        )
