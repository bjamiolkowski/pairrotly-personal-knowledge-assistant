"""Unit tests for RAG telemetry and structured logging."""

import json
import logging
from dataclasses import FrozenInstanceError

import pytest

from parrotly.observability.telemetry import RAGMetrics, log_rag_metrics


@pytest.fixture
def metrics():
    """Create sample RAG execution metrics."""
    return RAGMetrics(
        operation="answer",
        latency_ms=1250.5,
        retrieved_documents=5,
        model="llama3.1:8b",
        input_tokens=300,
        output_tokens=120,
    )


def test_log_rag_metrics_outputs_json(metrics, caplog):
    with caplog.at_level(
        logging.INFO,
        logger="parrotly.observability.telemetry",
    ):
        log_rag_metrics(metrics)

    assert len(caplog.records) == 1

    logged_data = json.loads(caplog.records[0].getMessage())

    assert logged_data == {
        "operation": "answer",
        "latency_ms": 1250.5,
        "retrieved_documents": 5,
        "model": "llama3.1:8b",
        "input_tokens": 300,
        "output_tokens": 120,
    }


def test_rag_metrics_defaults_to_unknown_token_usage():
    metrics = RAGMetrics(
        operation="summary",
        latency_ms=850.0,
        retrieved_documents=3,
        model="llama3.1:8b",
    )

    assert metrics.input_tokens is None
    assert metrics.output_tokens is None


def test_log_rag_metrics_preserves_missing_token_usage(caplog):
    metrics = RAGMetrics(
        operation="answer",
        latency_ms=500.0,
        retrieved_documents=2,
        model="llama3.1:8b",
    )

    with caplog.at_level(
        logging.INFO,
        logger="parrotly.observability.telemetry",
    ):
        log_rag_metrics(metrics)

    logged_data = json.loads(caplog.records[0].getMessage())

    assert logged_data["input_tokens"] is None
    assert logged_data["output_tokens"] is None


def test_rag_metrics_is_immutable(metrics):
    with pytest.raises(FrozenInstanceError):
        metrics.latency_ms = 2000.0


def test_telemetry_does_not_log_user_content(metrics, caplog):
    with caplog.at_level(
        logging.INFO,
        logger="parrotly.observability.telemetry",
    ):
        log_rag_metrics(metrics)

    logged_data = json.loads(caplog.records[0].getMessage())

    assert "query" not in logged_data
    assert "chat_history" not in logged_data
    assert "context" not in logged_data
    assert "documents" not in logged_data
