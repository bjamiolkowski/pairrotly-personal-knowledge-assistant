"""Record structured metrics for RAG pipeline execution."""

import json
import logging
from dataclasses import asdict, dataclass
from typing import Literal


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RAGMetrics:
    """Metrics collected during a single RAG request."""

    operation: str
    latency_ms: float
    retrieved_documents: int
    model: str
    status: Literal["success", "error", "cancelled"]
    input_tokens: int | None = None
    output_tokens: int | None = None


def log_rag_metrics(metrics: RAGMetrics) -> None:
    """Log RAG execution metrics as structured JSON."""
    logger.info(json.dumps(asdict(metrics)))