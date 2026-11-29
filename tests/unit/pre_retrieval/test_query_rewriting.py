"""Unit tests for LLM-based query correction and rewriting."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
)

from pairrotly.config import (
    QUERY_REWRITE_HISTORY_MESSAGE_CHARS,
    QUERY_REWRITE_HISTORY_MESSAGES,
    QUERY_REWRITE_MAX_CHARS,
)
from pairrotly.pre_retrieval.query_rewriting import (
    _clean_candidate,
    _recent_history,
    _response_text,
    _safe_rewrite,
    rewrite_query,
)


@pytest.fixture
def llm() -> Mock:
    """Provide a mock language model."""
    return Mock()


def test_corrects_merged_words_and_typos(llm: Mock) -> None:
    llm.invoke.return_value = AIMessage(
        content="What are the key findings?"
    )

    result = rewrite_query(
        "What arethe key findngs?",
        llm,
    )

    assert result == "What are the key findings?"
    llm.invoke.assert_called_once()


def test_polish_question_uses_same_workflow(llm: Mock) -> None:
    llm.invoke.return_value = AIMessage(
        content="Jakie są główne wnioski z raportu?"
    )

    result = rewrite_query(
        "Jakie sa glowne wnioskii z raportu?",
        llm,
    )

    assert result == "Jakie są główne wnioski z raportu?"
    llm.invoke.assert_called_once()


def test_contextual_followup_uses_history(llm: Mock) -> None:
    history = [
        HumanMessage(content="What is data validation?"),
        AIMessage(content="It checks the quality of data."),
    ]

    llm.invoke.return_value = AIMessage(
        content="What are the benefits of data validation?"
    )

    result = rewrite_query(
        "What are its benefits?",
        llm,
        chat_history=history,
    )

    assert result == "What are the benefits of data validation?"

    messages = llm.invoke.call_args.args[0]

    assert len(messages) == 2
    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)

    prompt = messages[1].content

    assert "What is data validation?" in prompt
    assert "It checks the quality of data." in prompt
    assert "What are its benefits?" in prompt

    llm.invoke.assert_called_once()


def test_preserves_original_when_model_fails(llm: Mock) -> None:
    llm.invoke.side_effect = TimeoutError("Model unavailable")

    original = "How dose this proces work?"

    assert rewrite_query(original, llm) == original

    llm.invoke.assert_called_once()


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_skips_empty_query(
    query: str,
    llm: Mock,
) -> None:
    assert rewrite_query(query, llm) == ""

    llm.invoke.assert_not_called()


def test_skips_query_exceeding_character_limit(
    llm: Mock,
) -> None:
    query = "A" * (QUERY_REWRITE_MAX_CHARS + 1)

    assert rewrite_query(query, llm) == query

    llm.invoke.assert_not_called()


def test_accepts_query_at_character_limit(
    llm: Mock,
) -> None:
    query = "A" * QUERY_REWRITE_MAX_CHARS

    llm.invoke.return_value = AIMessage(content=query)

    assert rewrite_query(query, llm) == query

    llm.invoke.assert_called_once()


@pytest.mark.parametrize(
    "content",
    [
        "",
        "   ",
        "I'm unable to comply with this request.",
        "Here is the explanation:\nThe process works as follows.",
    ],
)
def test_invalid_model_output_falls_back(
    content: str,
    llm: Mock,
) -> None:
    llm.invoke.return_value = AIMessage(content=content)

    original = "How does the process work?"

    assert rewrite_query(original, llm) == original


def test_rewrite_query_accepts_text_blocks(
    llm: Mock,
) -> None:
    llm.invoke.return_value = AIMessage(
        content=[
            {
                "type": "text",
                "text": "What is the main topic?",
            }
        ]
    )

    result = rewrite_query(
        "What is the main topik?",
        llm,
    )

    assert result == "What is the main topic?"


@pytest.mark.parametrize(
    "response",
    [
        "What is the main topic?",
        "Corrected question: What is the main topic?",
        "Rewritten query: What is the main topic?",
        "Corrected question:\nWhat is the main topic?",
        '"What is the main topic?"',
        "```\nWhat is the main topic?\n```",
    ],
)
def test_clean_candidate_accepts_valid_output(
    response: str,
) -> None:
    assert _clean_candidate(response) == (
        "What is the main topic?"
    )


@pytest.mark.parametrize(
    "response",
    [
        "",
        "   ",
        "Here is the explanation:\nThe main topic is data quality.",
        "- What is the main topic?",
        "* What is the main topic?",
        "1. What is the main topic?",
        "# Corrected question",
        "I cannot provide a corrected question.",
        "As an AI, I cannot answer.",
    ],
)
def test_clean_candidate_rejects_invalid_output(
    response: str,
) -> None:
    assert _clean_candidate(response) is None


@pytest.mark.parametrize(
    ("original", "candidate"),
    [
        (
            "What were the results in 2025?",
            "What were the results in 2026?",
        ),
        (
            "What were the results in 2025?",
            "What were the results in 12025?",
        ),
        (
            "Why did the value decrease by 50?",
            "Why did the value decrease by 500?",
        ),
        (
            "What changed by 15%?",
            "What changed by 150%?",
        ),
        (
            "What happened on 2025-01-15?",
            "What happened on 2025-01-16?",
        ),
        (
            "Why did the value fall to -10?",
            "Why did the value fall to 10?",
        ),
    ],
)
def test_safe_rewrite_rejects_changed_numbers(
    original: str,
    candidate: str,
) -> None:
    assert _safe_rewrite(original, candidate) == original


def test_safe_rewrite_preserves_numeric_constraints() -> None:
    original = "What were the reslts in 2025?"
    candidate = "What were the results in 2025?"

    assert _safe_rewrite(original, candidate) == candidate


def test_safe_rewrite_accepts_additional_context() -> None:
    original = "What were the results?"
    candidate = "What were the results of the 2025 report?"

    assert _safe_rewrite(original, candidate) == candidate


@pytest.mark.parametrize(
    ("original", "candidate"),
    [
        (
            "Why does it not work?",
            "Why does it work?",
        ),
        (
            "How does it work without a connection?",
            "How does it work with a connection?",
        ),
        (
            "Dlaczego to nie działa?",
            "Dlaczego to działa?",
        ),
    ],
)
def test_safe_rewrite_rejects_removed_negation(
    original: str,
    candidate: str,
) -> None:
    assert _safe_rewrite(original, candidate) == original


def test_safe_rewrite_rejects_unreasonably_long_output() -> None:
    original = "What is the main topic?"
    candidate = "Unrelated content. " * 100

    assert _safe_rewrite(original, candidate) == original


def test_safe_rewrite_handles_missing_candidate() -> None:
    original = "What is the main topic?"

    assert _safe_rewrite(original, None) == original


@pytest.mark.parametrize(
    "candidate",
    [
        "First line\nSecond line",
        "First line\rSecond line",
        "Invalid\x00content",
    ],
)
def test_safe_rewrite_rejects_invalid_characters(
    candidate: str,
) -> None:
    original = "What is the main topic?"

    assert _safe_rewrite(original, candidate) == original


def test_recent_history_keeps_human_and_ai_only() -> None:
    history = [
        SystemMessage(content="System instructions"),
        HumanMessage(content="Sample question"),
        AIMessage(content="Sample answer"),
    ]

    assert _recent_history(history) == (
        "human: Sample question\n"
        "ai: Sample answer"
    )


def test_recent_history_limits_message_count() -> None:
    history = [
        HumanMessage(content=f"Message {i}")
        for i in range(QUERY_REWRITE_HISTORY_MESSAGES + 3)
    ]

    result = _recent_history(history)

    expected = "\n".join(
        f"human: Message {i}"
        for i in range(
            3,
            QUERY_REWRITE_HISTORY_MESSAGES + 3,
        )
    )

    assert result == expected


def test_recent_history_limits_message_length() -> None:
    content = "A" * (
        QUERY_REWRITE_HISTORY_MESSAGE_CHARS + 100
    )

    result = _recent_history(
        [HumanMessage(content=content)]
    )

    assert result == (
        "human: "
        + "A" * QUERY_REWRITE_HISTORY_MESSAGE_CHARS
    )


def test_recent_history_removes_line_breaks() -> None:
    history = [
        HumanMessage(content="First line\nSecond line")
    ]

    assert _recent_history(history) == (
        "human: First line Second line"
    )


@pytest.mark.parametrize("history", [None, []])
def test_recent_history_handles_missing_messages(
    history: list | None,
) -> None:
    assert _recent_history(history) == "(none)"


def test_response_text_extracts_plain_text() -> None:
    response = AIMessage(content="Sample response")

    assert _response_text(response) == "Sample response"


def test_response_text_extracts_text_blocks() -> None:
    response = SimpleNamespace(
        content=[
            {"type": "text", "text": "Sample "},
            {"type": "text", "text": "response"},
        ]
    )

    assert _response_text(response) == "Sample response"


def test_response_text_ignores_unsupported_blocks() -> None:
    response = SimpleNamespace(
        content=[
            {"type": "text", "text": "Sample text"},
            {"type": "unknown", "value": "Ignored"},
        ]
    )

    assert _response_text(response) == "Sample text"


def test_response_text_handles_unsupported_content() -> None:
    response = SimpleNamespace(
        content={"unexpected": "value"}
    )

    assert _response_text(response) == ""


def test_response_text_handles_raw_string() -> None:
    assert _response_text("Sample response") == (
        "Sample response"
    )