"""Metrics for evaluating retrieval quality."""

from collections.abc import Sequence, Set


Source = tuple[str, int]


def recall_at_k(
    retrieved: Sequence[Source],
    relevant: Set[Source],
    k: int = 5,
) -> float:
    """Return the fraction of relevant sources retrieved at k."""
    if k <= 0:
        raise ValueError("k must be positive.")

    if not relevant:
        raise ValueError("Relevant sources cannot be empty.")

    retrieved_at_k = set(retrieved[:k])

    return len(retrieved_at_k & relevant) / len(relevant)


def reciprocal_rank_at_k(
    retrieved: Sequence[Source],
    relevant: Set[Source],
    k: int = 5,
) -> float:
    """Return the reciprocal rank of the first relevant source."""
    if k <= 0:
        raise ValueError("k must be positive.")

    if not relevant:
        raise ValueError("Relevant sources cannot be empty.")

    for rank, source in enumerate(retrieved[:k], start=1):
        if source in relevant:
            return 1.0 / rank

    return 0.0