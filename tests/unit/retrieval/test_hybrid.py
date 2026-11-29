"""Unit tests for hybrid retrieval."""

from unittest.mock import Mock

import numpy as np
import pytest
from langchain_core.documents import Document

from pairrotly.retrieval import hybrid


@pytest.fixture
def mock_embed_query(
    monkeypatch: pytest.MonkeyPatch,
) -> Mock:
    """Provide a mock query embedding function."""
    mock = Mock(
        return_value=np.array(
            [[1.0, 0.0, 0.0]],
            dtype=np.float32,
        )
    )

    monkeypatch.setattr(hybrid, "embed_query", mock)

    return mock


@pytest.fixture
def mock_search_hybrid(
    monkeypatch: pytest.MonkeyPatch,
) -> Mock:
    """Provide a mock hybrid search function."""
    mock = Mock(
        return_value=[
            (
                Document(
                    id="chunk-1",
                    page_content="Sample document content.",
                    metadata={"source": "document.txt"},
                ),
                0.032,
            )
        ]
    )

    monkeypatch.setattr(hybrid, "search_hybrid", mock)

    return mock


def test_hybrid_search(
    mock_embed_query: Mock,
    mock_search_hybrid: Mock,
) -> None:
    results = hybrid.hybrid_search(
        query="Sample query",
        top_k=5,
        dense_k=15,
        sparse_k=10,
        rrf_k=30,
    )

    mock_embed_query.assert_called_once_with("Sample query")

    mock_search_hybrid.assert_called_once_with(
        query_text="Sample query",
        query_vector=[1.0, 0.0, 0.0],
        top_k=5,
        dense_k=15,
        sparse_k=10,
        rrf_k=30,
    )

    assert results == mock_search_hybrid.return_value


def test_hybrid_search_uses_default_parameters(
    mock_embed_query: Mock,
    mock_search_hybrid: Mock,
) -> None:
    hybrid.hybrid_search("Sample query")

    mock_search_hybrid.assert_called_once_with(
        query_text="Sample query",
        query_vector=[1.0, 0.0, 0.0],
        top_k=hybrid.HYBRID_TOP_K,
        dense_k=hybrid.DENSE_TOP_K,
        sparse_k=hybrid.SPARSE_TOP_K,
        rrf_k=hybrid.RRF_K,
    )


def test_hybrid_search_strips_query(
    mock_embed_query: Mock,
    mock_search_hybrid: Mock,
) -> None:
    hybrid.hybrid_search("  Sample query \n")

    mock_embed_query.assert_called_once_with("Sample query")

    mock_search_hybrid.assert_called_once_with(
        query_text="Sample query",
        query_vector=[1.0, 0.0, 0.0],
        top_k=hybrid.HYBRID_TOP_K,
        dense_k=hybrid.DENSE_TOP_K,
        sparse_k=hybrid.SPARSE_TOP_K,
        rrf_k=hybrid.RRF_K,
    )


def test_hybrid_search_returns_empty_results(
    mock_embed_query: Mock,
    mock_search_hybrid: Mock,
) -> None:
    mock_search_hybrid.return_value = []

    results = hybrid.hybrid_search("Sample query")

    assert results == []


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_hybrid_search_rejects_empty_query(
    query: str,
    mock_embed_query: Mock,
    mock_search_hybrid: Mock,
) -> None:
    with pytest.raises(ValueError, match="Query cannot be empty"):
        hybrid.hybrid_search(query)

    mock_embed_query.assert_not_called()
    mock_search_hybrid.assert_not_called()


@pytest.mark.parametrize(
    "parameters",
    [
        {"top_k": 0},
        {"top_k": -1},
        {"dense_k": 0},
        {"dense_k": -1},
        {"sparse_k": 0},
        {"sparse_k": -1},
        {"rrf_k": 0},
        {"rrf_k": -1},
    ],
)
def test_hybrid_search_rejects_invalid_parameters(
    parameters: dict[str, int],
    mock_embed_query: Mock,
    mock_search_hybrid: Mock,
) -> None:
    with pytest.raises(
        ValueError,
        match="Retrieval parameters must be greater than zero",
    ):
        hybrid.hybrid_search("Sample query", **parameters)

    mock_embed_query.assert_not_called()
    mock_search_hybrid.assert_not_called()


def test_hybrid_search_propagates_embedding_error(
    mock_embed_query: Mock,
    mock_search_hybrid: Mock,
) -> None:
    mock_embed_query.side_effect = RuntimeError(
        "Embedding generation failed"
    )

    with pytest.raises(
        RuntimeError,
        match="Embedding generation failed",
    ):
        hybrid.hybrid_search("Sample query")

    mock_search_hybrid.assert_not_called()


def test_hybrid_search_propagates_search_error(
    mock_embed_query: Mock,
    mock_search_hybrid: Mock,
) -> None:
    mock_search_hybrid.side_effect = RuntimeError(
        "Hybrid search failed"
    )

    with pytest.raises(
        RuntimeError,
        match="Hybrid search failed",
    ):
        hybrid.hybrid_search("Sample query")