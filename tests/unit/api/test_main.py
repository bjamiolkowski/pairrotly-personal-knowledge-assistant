"""Unit tests for the Parrotly FastAPI application."""

from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

import api.main as api_module


@pytest.fixture
def api_client(monkeypatch):
    """Start the API with a mocked RAG pipeline."""
    pipeline = Mock()
    pipeline.answer.return_value = "Test answer. [1]"

    build_pipeline = Mock(return_value=pipeline)
    monkeypatch.setattr(api_module, "build_pipeline", build_pipeline)

    with TestClient(api_module.app) as client:
        yield client, pipeline, build_pipeline


def test_health_endpoint(api_client):
    client, _, _ = api_client

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ask_returns_answer(api_client):
    client, pipeline, _ = api_client

    response = client.post(
        "/ask",
        json={"query": "What is EBITDA?"},
    )

    assert response.status_code == 200
    assert response.json() == {"answer": "Test answer. [1]"}

    pipeline.answer.assert_called_once_with(
        query="What is EBITDA?",
        chat_history=[],
    )


def test_ask_converts_conversation_history(api_client):
    client, pipeline, _ = api_client

    response = client.post(
        "/ask",
        json={
            "query": "And in 2024?",
            "history": [
                {
                    "role": "user",
                    "content": "What was Apple's revenue in 2023?",
                },
                {
                    "role": "assistant",
                    "content": "Apple reported its revenue for 2023.",
                },
            ],
        },
    )

    assert response.status_code == 200

    kwargs = pipeline.answer.call_args.kwargs
    history = kwargs["chat_history"]

    assert kwargs["query"] == "And in 2024?"
    assert isinstance(history[0], HumanMessage)
    assert isinstance(history[1], AIMessage)
    assert history[0].content == "What was Apple's revenue in 2023?"
    assert history[1].content == "Apple reported its revenue for 2023."


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"query": ""},
        {"query": "   "},
        {
            "query": "Test",
            "history": [{"role": "system", "content": "Invalid"}],
        },
        {
            "query": "Test",
            "history": [{"role": "user", "content": ""}],
        },
    ],
)
def test_ask_rejects_invalid_requests(api_client, payload):
    client, pipeline, _ = api_client

    response = client.post("/ask", json=payload)

    assert response.status_code == 422
    pipeline.answer.assert_not_called()


def test_ask_returns_503_when_pipeline_is_unavailable(api_client):
    client, pipeline, _ = api_client

    client.app.state.pipeline = None

    response = client.post(
        "/ask",
        json={"query": "What is RAG?"},
    )

    assert response.status_code == 503
    assert response.json() == {
        "detail": "RAG pipeline is not ready."
    }

    pipeline.answer.assert_not_called()


def test_ask_handles_pipeline_errors(api_client):
    client, pipeline, _ = api_client

    pipeline.answer.side_effect = RuntimeError("Internal model error")

    response = client.post(
        "/ask",
        json={"query": "What is RAG?"},
    )

    assert response.status_code == 500
    assert response.json() == {
        "detail": "Failed to generate an answer."
    }
    assert "Internal model error" not in response.text


def test_pipeline_is_initialized_once(api_client):
    client, pipeline, build_pipeline = api_client

    client.post("/ask", json={"query": "First question"})
    client.post("/ask", json={"query": "Second question"})

    build_pipeline.assert_called_once()
    assert pipeline.answer.call_count == 2


def test_lifespan_releases_pipeline(monkeypatch):
    pipeline = Mock()
    monkeypatch.setattr(
        api_module,
        "build_pipeline",
        Mock(return_value=pipeline),
    )

    with TestClient(api_module.app) as client:
        assert client.app.state.pipeline is pipeline

    assert api_module.app.state.pipeline is None