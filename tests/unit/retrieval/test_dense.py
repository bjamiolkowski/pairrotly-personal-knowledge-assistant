"""Unit tests for dense retrieval."""

from unittest.mock import Mock

import numpy as np
import pytest
from langchain_core.documents import Document

from pairrotly.retrieval import dense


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

    monkeypatch.setattr(dense, "embed_query", mock)

    return mock


@pytest.fixture
def mock_search_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> Mock:
    """Provide a mock vector search function."""
    mock = Mock(
        return_value=[
            (
                Document(
                    id="chunk-1",
                    page_content="Sample document content.",
                    metadata={"source": "document.txt"},
                ),
                0.95,
            )
        ]
    )

    monkeypatch.setattr(dense, "search_vectors", mock)

    return mock


def test_dense_search(
    mock_embed_query: Mock,
    mock_search_vectors: Mock,
) -> None:
    results = dense.dense_search("Sample query", top_k=5)

    mock_embed_query.assert_called_once_with("Sample query")

    mock_search_vectors.assert_called_once_with(
        query_vector=[1.0, 0.0, 0.0],
        top_k=5,
    )

    assert results == mock_search_vectors.return_value


def test_dense_search_uses_default_top_k(
    mock_embed_query: Mock,
    mock_search_vectors: Mock,
) -> None:
    dense.dense_search("Sample query")

    mock_search_vectors.assert_called_once_with(
        query_vector=[1.0, 0.0, 0.0],
        top_k=dense.DENSE_TOP_K,
    )


def test_dense_search_strips_query(
    mock_embed_query: Mock,
    mock_search_vectors: Mock,
) -> None:
    dense.dense_search("  Sample query \n")

    mock_embed_query.assert_called_once_with("Sample query")


def test_dense_search_returns_empty_results(
    mock_embed_query: Mock,
    mock_search_vectors: Mock,
) -> None:
    mock_search_vectors.return_value = []

    results = dense.dense_search("Sample query")

    assert results == []


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_dense_search_rejects_empty_query(
    query: str,
    mock_embed_query: Mock,
    mock_search_vectors: Mock,
) -> None:
    with pytest.raises(ValueError, match="Query cannot be empty"):
        dense.dense_search(query)

    mock_embed_query.assert_not_called()
    mock_search_vectors.assert_not_called()


@pytest.mark.parametrize("top_k", [0, -1])
def test_dense_search_rejects_invalid_top_k(
    top_k: int,
    mock_embed_query: Mock,
    mock_search_vectors: Mock,
) -> None:
    with pytest.raises(
        ValueError,
        match="top_k must be greater than zero",
    ):
        dense.dense_search("Sample query", top_k=top_k)

    mock_embed_query.assert_not_called()
    mock_search_vectors.assert_not_called()


def test_dense_search_propagates_embedding_error(
    mock_embed_query: Mock,
    mock_search_vectors: Mock,
) -> None:
    mock_embed_query.side_effect = RuntimeError(
        "Embedding generation failed"
    )

    with pytest.raises(
        RuntimeError,
        match="Embedding generation failed",
    ):
        dense.dense_search("Sample query")

    mock_search_vectors.assert_not_called()


def test_dense_search_propagates_search_error(
    mock_embed_query: Mock,
    mock_search_vectors: Mock,
) -> None:
    mock_search_vectors.side_effect = RuntimeError(
        "Vector search failed"
    )

    with pytest.raises(
        RuntimeError,
        match="Vector search failed",
    ):
        dense.dense_search("Sample query")