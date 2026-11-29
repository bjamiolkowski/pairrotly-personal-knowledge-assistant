"""Unit tests for RAG telemetry and structured logging."""

import json
import logging
from dataclasses import FrozenInstanceError
from typing import Literal

import pytest

from pairrotly.observability import telemetry
from pairrotly.observability.telemetry import RAGMetrics, log_rag_metrics


@pytest.fixture
def metrics() -> RAGMetrics:
    """Provide sample RAG execution metrics."""
    return RAGMetrics(
        operation="answer",
        latency_ms=1250.5,
        retrieved_documents=5,
        model="test-model",
        status="success",
        input_tokens=300,
        output_tokens=120,
    )


def test_log_rag_metrics_outputs_json(
    metrics: RAGMetrics,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(
        logging.INFO,
        logger=telemetry.__name__,
    ):
        log_rag_metrics(metrics)

    assert len(caplog.records) == 1

    logged_data = json.loads(
        caplog.records[0].getMessage()
    )

    assert logged_data == {
        "operation": "answer",
        "latency_ms": 1250.5,
        "retrieved_documents": 5,
        "model": "test-model",
        "status": "success",
        "input_tokens": 300,
        "output_tokens": 120,
    }


def test_rag_metrics_defaults_to_unknown_token_usage() -> None:
    metrics = RAGMetrics(
        operation="summary",
        latency_ms=850.0,
        retrieved_documents=3,
        model="test-model",
        status="success",
    )

    assert metrics.input_tokens is None
    assert metrics.output_tokens is None


def test_log_rag_metrics_preserves_missing_token_usage(
    caplog: pytest.LogCaptureFixture,
) -> None:
    metrics = RAGMetrics(
        operation="answer",
        latency_ms=500.0,
        retrieved_documents=2,
        model="test-model",
        status="success",
    )

    with caplog.at_level(
        logging.INFO,
        logger=telemetry.__name__,
    ):
        log_rag_metrics(metrics)

    logged_data = json.loads(
        caplog.records[0].getMessage()
    )

    assert logged_data["input_tokens"] is None
    assert logged_data["output_tokens"] is None


@pytest.mark.parametrize(
    "status",
    ["success", "error", "cancelled"],
)
def test_log_rag_metrics_preserves_execution_status(
    status: Literal["success", "error", "cancelled"],
    caplog: pytest.LogCaptureFixture,
) -> None:
    metrics = RAGMetrics(
        operation="answer_stream",
        latency_ms=500.0,
        retrieved_documents=2,
        model="test-model",
        status=status,
    )

    with caplog.at_level(
        logging.INFO,
        logger=telemetry.__name__,
    ):
        log_rag_metrics(metrics)

    logged_data = json.loads(
        caplog.records[0].getMessage()
    )

    assert logged_data["status"] == status


def test_rag_metrics_is_immutable(
    metrics: RAGMetrics,
) -> None:
    with pytest.raises(FrozenInstanceError):
        metrics.latency_ms = 2000.0


def test_telemetry_does_not_log_user_content(
    metrics: RAGMetrics,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(
        logging.INFO,
        logger=telemetry.__name__,
    ):
        log_rag_metrics(metrics)

    logged_data = json.loads(
        caplog.records[0].getMessage()
    )

    assert "query" not in logged_data
    assert "chat_history" not in logged_data
    assert "context" not in logged_data
    assert "documents" not in logged_data