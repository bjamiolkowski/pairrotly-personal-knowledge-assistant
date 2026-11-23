"""Unit tests for document summary generation."""

import pytest

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from parrotly.generation.summary import (
    SUMMARY_PROMPT,
    generate_summary,
)


@pytest.fixture
def llm():
    """Create a deterministic chat model."""
    return FakeListChatModel(
        responses=["Apple's revenue declined in 2023. [1]"]
    )


def test_generate_summary_returns_model_response(llm):
    result = generate_summary(
        topic="Summarize Apple's 2023 financial performance.",
        context="[1]\nApple's revenue declined in 2023.",
        llm=llm,
    )

    assert result == "Apple's revenue declined in 2023. [1]"


def test_generate_summary_strips_whitespace():
    llm = FakeListChatModel(
        responses=["  Sample summary. \n"]
    )

    result = generate_summary(
        topic="Summarize the document.",
        context="[1]\nSample document.",
        llm=llm,
    )

    assert result == "Sample summary."


def test_summary_prompt_includes_topic_and_context():
    messages = SUMMARY_PROMPT.format_messages(
        topic="Financial performance",
        context="[1]\nRevenue increased by 10%.",
    )

    assert len(messages) == 2
    assert "Financial performance" in messages[-1].content
    assert "Revenue increased by 10%." in messages[-1].content
    assert "only source of factual information" in messages[0].content


@pytest.mark.parametrize("topic", ["", "   ", "\n\t"])
def test_generate_summary_rejects_empty_topic(topic, llm):
    with pytest.raises(ValueError, match="Topic cannot be empty"):
        generate_summary(
            topic=topic,
            context="Sample context.",
            llm=llm,
        )


@pytest.mark.parametrize("context", ["", "   ", "\n\t"])
def test_generate_summary_rejects_empty_context(context, llm):
    with pytest.raises(ValueError, match="Context cannot be empty"):
        generate_summary(
            topic="Summarize this document.",
            context=context,
            llm=llm,
        )


def test_generate_summary_rejects_empty_model_response():
    llm = FakeListChatModel(responses=["   "])

    with pytest.raises(
        ValueError,
        match="Model returned an empty summary",
    ):
        generate_summary(
            topic="Summarize the document.",
            context="[1]\nSample document.",
            llm=llm,
        )