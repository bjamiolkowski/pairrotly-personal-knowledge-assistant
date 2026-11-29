"""Unit tests for grounded document summary generation."""

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from pairrotly.generation.summary import (
    SUMMARY_PROMPT,
    generate_summary,
)


@pytest.fixture
def llm() -> FakeListChatModel:
    """Provide a deterministic chat model."""
    return FakeListChatModel(
        responses=["The document describes three processing stages. [1]"]
    )


def test_generate_summary_returns_model_response(
    llm: FakeListChatModel,
) -> None:
    result = generate_summary(
        topic="Summarize the processing stages.",
        context="[1]\nThe document describes three processing stages.",
        llm=llm,
    )

    assert result == (
        "The document describes three processing stages. [1]"
    )


def test_generate_summary_strips_whitespace() -> None:
    llm = FakeListChatModel(
        responses=["  Sample summary. \n"]
    )

    result = generate_summary(
        topic="Summarize the document.",
        context="[1]\nSample document content.",
        llm=llm,
    )

    assert result == "Sample summary."


def test_summary_prompt_includes_topic_and_context() -> None:
    messages = SUMMARY_PROMPT.format_messages(
        topic="Processing stages",
        context="[1]\nThe process consists of three stages.",
    )

    assert len(messages) == 2

    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)

    assert "Processing stages" in messages[1].content
    assert (
        "The process consists of three stages."
        in messages[1].content
    )
    assert (
        "only source of factual information"
        in messages[0].content
    )


def test_summary_prompt_restricts_citations() -> None:
    messages = SUMMARY_PROMPT.format_messages(
        topic="Sample topic",
        context="[1]\nSample document content.",
    )

    assert (
        "Only cite document numbers present in the retrieved context."
        in messages[0].content
    )


class RecordingChatModel(FakeListChatModel):
    """Capture messages passed to the chat model."""

    received_messages: list = []

    def _call(self, messages, *args, **kwargs) -> str:
        self.received_messages = messages

        return super()._call(messages, *args, **kwargs)


def test_generate_summary_strips_input_whitespace() -> None:
    llm = RecordingChatModel(
        responses=["Sample summary."]
    )

    generate_summary(
        topic="  Sample topic \n",
        context="  Sample context. \n",
        llm=llm,
    )

    assert llm.received_messages[-1].content == (
        "Topic or summarization request:\n"
        "Sample topic\n\n"
        "Retrieved documents:\n<context>\n"
        "Sample context.\n"
        "</context>"
    )


@pytest.mark.parametrize("topic", ["", "   ", "\n\t"])
def test_generate_summary_rejects_empty_topic(
    topic: str,
    llm: FakeListChatModel,
) -> None:
    with pytest.raises(
        ValueError,
        match="Topic cannot be empty",
    ):
        generate_summary(
            topic=topic,
            context="Sample context.",
            llm=llm,
        )


@pytest.mark.parametrize("context", ["", "   ", "\n\t"])
def test_generate_summary_rejects_empty_context(
    context: str,
    llm: FakeListChatModel,
) -> None:
    with pytest.raises(
        ValueError,
        match="Context cannot be empty",
    ):
        generate_summary(
            topic="Summarize the document.",
            context=context,
            llm=llm,
        )


@pytest.mark.parametrize("response", ["", "   ", "\n\t"])
def test_generate_summary_rejects_empty_model_response(
    response: str,
) -> None:
    llm = FakeListChatModel(responses=[response])

    with pytest.raises(
        ValueError,
        match="Model returned an empty summary",
    ):
        generate_summary(
            topic="Summarize the document.",
            context="[1]\nSample document content.",
            llm=llm,
        )


class FailingChatModel(FakeListChatModel):
    """Simulate a model invocation failure."""

    def _call(self, *args, **kwargs) -> str:
        raise RuntimeError("Model invocation failed")


def test_generate_summary_propagates_model_error() -> None:
    llm = FailingChatModel(
        responses=["Unused response"]
    )

    with pytest.raises(
        RuntimeError,
        match="Model invocation failed",
    ):
        generate_summary(
            topic="Summarize the document.",
            context="Sample context.",
            llm=llm,
        )