"""Unit tests for sparse retrieval."""

from unittest.mock import Mock

import pytest
from langchain_core.documents import Document

from pairrotly.retrieval import sparse


@pytest.fixture
def mock_search_sparse(
    monkeypatch: pytest.MonkeyPatch,
) -> Mock:
    """Provide a mock sparse search function."""
    mock = Mock(
        return_value=[
            (
                Document(
                    id="chunk-1",
                    page_content="Sample document content.",
                    metadata={"source": "document.txt"},
                ),
                2.5,
            )
        ]
    )

    monkeypatch.setattr(sparse, "search_sparse", mock)

    return mock


def test_sparse_search(
    mock_search_sparse: Mock,
) -> None:
    results = sparse.sparse_search("Sample query", top_k=5)

    mock_search_sparse.assert_called_once_with(
        query_text="Sample query",
        top_k=5,
    )

    assert results == mock_search_sparse.return_value


def test_sparse_search_uses_default_top_k(
    mock_search_sparse: Mock,
) -> None:
    sparse.sparse_search("Sample query")

    mock_search_sparse.assert_called_once_with(
        query_text="Sample query",
        top_k=sparse.SPARSE_TOP_K,
    )


def test_sparse_search_strips_query(
    mock_search_sparse: Mock,
) -> None:
    sparse.sparse_search("  Sample query \n")

    mock_search_sparse.assert_called_once_with(
        query_text="Sample query",
        top_k=sparse.SPARSE_TOP_K,
    )


def test_sparse_search_returns_empty_results(
    mock_search_sparse: Mock,
) -> None:
    mock_search_sparse.return_value = []

    results = sparse.sparse_search("Sample query")

    assert results == []


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_sparse_search_rejects_empty_query(
    query: str,
    mock_search_sparse: Mock,
) -> None:
    with pytest.raises(ValueError, match="Query cannot be empty"):
        sparse.sparse_search(query)

    mock_search_sparse.assert_not_called()


@pytest.mark.parametrize("top_k", [0, -1])
def test_sparse_search_rejects_invalid_top_k(
    top_k: int,
    mock_search_sparse: Mock,
) -> None:
    with pytest.raises(
        ValueError,
        match="top_k must be greater than zero",
    ):
        sparse.sparse_search("Sample query", top_k=top_k)

    mock_search_sparse.assert_not_called()


def test_sparse_search_propagates_search_error(
    mock_search_sparse: Mock,
) -> None:
    mock_search_sparse.side_effect = RuntimeError(
        "Sparse search failed"
    )

    with pytest.raises(
        RuntimeError,
        match="Sparse search failed",
    ):
        sparse.sparse_search("Sample query")