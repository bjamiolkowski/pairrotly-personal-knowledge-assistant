"""Unit tests for FastAPI request and response schemas."""

import pytest
from pydantic import ValidationError

from api.schemas import AskRequest, AskResponse, ChatMessage


@pytest.mark.parametrize("role", ["user", "assistant"])
def test_chat_message_accepts_valid_roles(role):
    message = ChatMessage(role=role, content="Hello")

    assert message.role == role
    assert message.content == "Hello"


def test_chat_message_rejects_invalid_role():
    with pytest.raises(ValidationError):
        ChatMessage(role="system", content="Hello")


@pytest.mark.parametrize("content", ["", "   ", "\n\t"])
def test_chat_message_rejects_empty_content(content):
    with pytest.raises(ValidationError, match="Message content cannot be empty"):
        ChatMessage(role="user", content=content)


def test_ask_request_with_history():
    request = AskRequest(
        query="And in 2024?",
        history=[
            ChatMessage(role="user", content="Revenue in 2023?"),
            ChatMessage(role="assistant", content="Revenue was $100M."),
        ],
    )

    assert request.query == "And in 2024?"
    assert len(request.history) == 2
    assert request.history[0].role == "user"
    assert request.history[1].role == "assistant"


def test_ask_request_defaults_to_empty_history():
    request = AskRequest(query="What is EBITDA?")

    assert request.history == []


def test_ask_request_history_is_not_shared():
    first = AskRequest(query="First question")
    second = AskRequest(query="Second question")

    first.history.append(
        ChatMessage(role="user", content="Follow-up")
    )

    assert len(first.history) == 1
    assert second.history == []


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_ask_request_rejects_empty_query(query):
    with pytest.raises(ValidationError, match="Query cannot be empty"):
        AskRequest(query=query)


def test_ask_request_rejects_missing_query():
    with pytest.raises(ValidationError):
        AskRequest()


def test_ask_request_validates_history_messages():
    with pytest.raises(ValidationError):
        AskRequest(
            query="What is EBITDA?",
            history=[
                {"role": "system", "content": "Invalid role"},
            ],
        )


def test_ask_response_serialization():
    response = AskResponse(answer="EBITDA is a financial metric.")

    assert response.model_dump() == {
        "answer": "EBITDA is a financial metric."
    }