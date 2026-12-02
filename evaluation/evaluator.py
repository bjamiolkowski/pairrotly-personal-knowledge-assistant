"""Evaluate retrieval performance against reference sources."""

from collections.abc import Callable, Sequence
from statistics import mean
from time import perf_counter

from evaluation.metrics import (
    Source,
    recall_at_k,
    reciprocal_rank_at_k,
)


Retriever = Callable[[str, int], Sequence[Source]]


def get_reference_sources(record: dict) -> set[Source]:
    """Extract relevant document-page pairs from FinanceBench."""
    return {
        (evidence["doc_name"], evidence["evidence_page_num"])
        for evidence in record["evidence"]
    }


def evaluate_retrieval(
    records: Sequence[dict],
    retrieve: Retriever,
    k: int = 5,
) -> list[dict]:
    """Evaluate retrieval quality for each question."""
    if k <= 0:
        raise ValueError("k must be positive.")

    results = []

    for record in records:
        question = record["question"]
        relevant = get_reference_sources(record)

        start = perf_counter()
        retrieved = list(retrieve(question, k))
        latency = perf_counter() - start

        results.append(
            {
                "question_id": record["financebench_id"],
                "question": question,
                "reference_sources": sorted(relevant),
                "retrieved_sources": retrieved[:k],
                "recall_at_k": recall_at_k(
                    retrieved, relevant, k
                ),
                "reciprocal_rank_at_k": reciprocal_rank_at_k(
                    retrieved, relevant, k
                ),
                "latency_seconds": latency,
            }
        )

    return results


def aggregate_results(results: Sequence[dict]) -> dict:
    """Aggregate question-level retrieval metrics."""
    if not results:
        raise ValueError("Evaluation results cannot be empty.")

    return {
        "num_questions": len(results),
        "recall_at_k": mean(
            row["recall_at_k"] for row in results
        ),
        "mrr_at_k": mean(
            row["reciprocal_rank_at_k"] for row in results
        ),
        "mean_latency_seconds": mean(
            row["latency_seconds"] for row in results
        ),
    }