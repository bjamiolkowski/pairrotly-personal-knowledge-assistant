import pytest

from evaluation.metrics import (
    recall_at_k,
    reciprocal_rank_at_k,
)


RELEVANT = {("report", 5)}

RETRIEVED = [
    ("report", 2),
    ("report", 5),
    ("report", 8),
]


def test_recall_at_k():
    assert recall_at_k(RETRIEVED, RELEVANT) == 1.0


def test_recall_at_k_missing_source():
    assert recall_at_k(RETRIEVED, RELEVANT, k=1) == 0.0


def test_recall_at_k_multiple_sources():
    relevant = {("report", 5), ("report", 10)}

    assert recall_at_k(RETRIEVED, relevant) == 0.5


def test_reciprocal_rank_at_k():
    assert reciprocal_rank_at_k(RETRIEVED, RELEVANT) == 0.5


def test_reciprocal_rank_at_k_missing_source():
    assert reciprocal_rank_at_k(
        RETRIEVED, RELEVANT, k=1
    ) == 0.0


def test_invalid_k():
    with pytest.raises(ValueError):
        recall_at_k(RETRIEVED, RELEVANT, k=0)


def test_empty_relevant_sources():
    with pytest.raises(ValueError):
        recall_at_k(RETRIEVED, set())