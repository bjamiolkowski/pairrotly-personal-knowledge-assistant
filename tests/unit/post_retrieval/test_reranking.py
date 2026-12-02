"""Unit tests for cross-encoder document reranking."""

from unittest.mock import Mock

import numpy as np
import pytest
from langchain_core.documents import Document

from pairrotly.post_retrieval import reranking


class FakeCrossEncoder:
    """Provide deterministic relevance scores without loading a model."""

    def __init__(self) -> None:
        self.calls: list[list[tuple[str, str]]] = []
        self.scores = {
            "Low relevance": 0.1,
            "High relevance": 0.9,
            "Medium relevance": 0.5,
            "Source: low\nLow relevance": 0.1,
            "Source: high\nHigh relevance": 0.9,
            "Source: medium\nMedium relevance": 0.5,
        }

    def predict(
        self,
        pairs: list[tuple[str, str]],
    ) -> list[float]:
        self.calls.append(pairs)

        return [self.scores[text] for _, text in pairs]


@pytest.fixture
def documents() -> list[Document]:
    """Provide sample documents with different relevance levels."""
    return [
        Document(
            id="chunk-1",
            page_content="Low relevance",
            metadata={"source": "low.txt"},
        ),
        Document(
            id="chunk-2",
            page_content="High relevance",
            metadata={"source": "high.txt"},
        ),
        Document(
            id="chunk-3",
            page_content="Medium relevance",
            metadata={"source": "medium.txt"},
        ),
    ]


@pytest.fixture
def reranker() -> FakeCrossEncoder:
    """Provide a deterministic cross-encoder substitute."""
    return FakeCrossEncoder()


def test_rerank_documents_orders_by_relevance(
    documents: list[Document],
    reranker: FakeCrossEncoder,
) -> None:
    results = reranking.rerank_documents(
        "Sample query",
        documents,
        reranker,
        top_k=3,
    )

    assert [doc.page_content for doc in results] == [
        "High relevance",
        "Medium relevance",
        "Low relevance",
    ]


def test_rerank_documents_preserves_document_identity(
    documents: list[Document],
    reranker: FakeCrossEncoder,
) -> None:
    results = reranking.rerank_documents(
        "Sample query",
        documents,
        reranker,
    )

    assert results[0] is documents[1]
    assert results[0].id == "chunk-2"
    assert results[0].metadata == {"source": "high.txt"}


def test_rerank_documents_passes_query_document_pairs(
    documents: list[Document],
    reranker: FakeCrossEncoder,
) -> None:
    reranking.rerank_documents(
        "Sample query",
        documents,
        reranker,
    )

    assert reranker.calls == [
        [
            ("Sample query", "Source: low\nLow relevance"),
            ("Sample query", "Source: high\nHigh relevance"),
            ("Sample query", "Source: medium\nMedium relevance"),
        ]
    ]


def test_rerank_documents_respects_top_k(
    documents: list[Document],
    reranker: FakeCrossEncoder,
) -> None:
    results = reranking.rerank_documents(
        "Sample query",
        documents,
        reranker,
        top_k=1,
    )

    assert len(results) == 1
    assert results[0] is documents[1]


def test_rerank_documents_uses_default_top_k(
    reranker: FakeCrossEncoder,
) -> None:
    documents = [
        Document(page_content="High relevance")
        for _ in range(reranking.RERANK_TOP_K + 2)
    ]

    results = reranking.rerank_documents(
        "Sample query",
        documents,
        reranker,
    )

    assert len(results) == reranking.RERANK_TOP_K


def test_rerank_documents_handles_top_k_above_document_count(
    documents: list[Document],
    reranker: FakeCrossEncoder,
) -> None:
    results = reranking.rerank_documents(
        "Sample query",
        documents,
        reranker,
        top_k=10,
    )

    assert len(results) == len(documents)


def test_rerank_documents_strips_query(
    documents: list[Document],
    reranker: FakeCrossEncoder,
) -> None:
    reranking.rerank_documents(
        "  Sample query \n",
        documents,
        reranker,
    )

    assert all(
        query == "Sample query"
        for query, _ in reranker.calls[0]
    )


def test_rerank_documents_returns_empty_for_no_documents(
    reranker: FakeCrossEncoder,
) -> None:
    results = reranking.rerank_documents(
        "Sample query",
        [],
        reranker,
    )

    assert results == []
    assert reranker.calls == []


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_rerank_documents_rejects_empty_query(
    query: str,
    documents: list[Document],
    reranker: FakeCrossEncoder,
) -> None:
    with pytest.raises(ValueError, match="Query cannot be empty"):
        reranking.rerank_documents(
            query,
            documents,
            reranker,
        )

    assert reranker.calls == []


@pytest.mark.parametrize("top_k", [0, -1])
def test_rerank_documents_rejects_invalid_top_k(
    top_k: int,
    documents: list[Document],
    reranker: FakeCrossEncoder,
) -> None:
    with pytest.raises(
        ValueError,
        match="top_k must be greater than zero",
    ):
        reranking.rerank_documents(
            "Sample query",
            documents,
            reranker,
            top_k=top_k,
        )

    assert reranker.calls == []


@pytest.mark.parametrize(
    "scores",
    [
        [],
        [0.9],
        [0.1, 0.9, 0.5, 0.3],
        [[0.1], [0.9], [0.5]],
        0.9,
    ],
)
def test_rerank_documents_rejects_invalid_scores_shape(
    scores,
    documents: list[Document],
    reranker: FakeCrossEncoder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        reranker,
        "predict",
        lambda _: scores,
    )

    with pytest.raises(
        ValueError,
        match="unexpected number or shape of scores",
    ):
        reranking.rerank_documents(
            "Sample query",
            documents,
            reranker,
        )


@pytest.mark.parametrize(
    "invalid_score",
    [np.nan, np.inf, -np.inf],
)
def test_rerank_documents_rejects_non_finite_scores(
    invalid_score: float,
    documents: list[Document],
    reranker: FakeCrossEncoder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        reranker,
        "predict",
        lambda _: [0.1, invalid_score, 0.5],
    )

    with pytest.raises(
        ValueError,
        match="non-finite scores",
    ):
        reranking.rerank_documents(
            "Sample query",
            documents,
            reranker,
        )


def test_rerank_documents_preserves_order_for_equal_scores(
    documents: list[Document],
    reranker: FakeCrossEncoder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        reranker,
        "predict",
        lambda _: [0.5, 0.5, 0.5],
    )

    results = reranking.rerank_documents(
        "Sample query",
        documents,
        reranker,
        top_k=3,
    )

    assert results == documents


def test_rerank_documents_propagates_prediction_error(
    documents: list[Document],
    reranker: FakeCrossEncoder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        reranker,
        "predict",
        Mock(side_effect=RuntimeError("Prediction failed")),
    )

    with pytest.raises(RuntimeError, match="Prediction failed"):
        reranking.rerank_documents(
            "Sample query",
            documents,
            reranker,
        )


def test_build_reranker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_model = FakeCrossEncoder()
    mock_constructor = Mock(return_value=fake_model)

    monkeypatch.setattr(
        reranking,
        "CrossEncoder",
        mock_constructor,
    )

    result = reranking.build_reranker(
        model_name="test-model",
    )

    assert result is fake_model
    mock_constructor.assert_called_once_with("test-model")


def test_build_reranker_uses_default_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_constructor = Mock()

    monkeypatch.setattr(
        reranking,
        "CrossEncoder",
        mock_constructor,
    )

    reranking.build_reranker()

    mock_constructor.assert_called_once_with(
        reranking.DEFAULT_RERANKER_MODEL,
    )


def test_build_reranker_strips_model_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_constructor = Mock()

    monkeypatch.setattr(
        reranking,
        "CrossEncoder",
        mock_constructor,
    )

    reranking.build_reranker(
        model_name="  test-model  ",
    )

    mock_constructor.assert_called_once_with("test-model")


@pytest.mark.parametrize("model_name", ["", "   ", "\n\t"])
def test_build_reranker_rejects_empty_model_name(
    model_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_constructor = Mock()

    monkeypatch.setattr(
        reranking,
        "CrossEncoder",
        mock_constructor,
    )

    with pytest.raises(
        ValueError,
        match="Model name cannot be empty",
    ):
        reranking.build_reranker(model_name=model_name)

    mock_constructor.assert_not_called()


def test_rerank_documents_formats_source_metadata() -> None:
    document = Document(
        page_content="Annual revenue increased.",
        metadata={"source": "MICROSOFT_2022_10K.pdf"},
    )

    reranker = Mock()
    reranker.predict.return_value = [0.9]

    results = reranking.rerank_documents(
        "What was Microsoft's revenue?",
        [document],
        reranker,
    )

    reranker.predict.assert_called_once_with(
        [
            (
                "What was Microsoft's revenue?",
                "Source: MICROSOFT 2022 10K\nAnnual revenue increased.",
            )
        ]
    )

    assert results[0] is document
    assert document.page_content == "Annual revenue increased."
    assert document.metadata == {
        "source": "MICROSOFT_2022_10K.pdf",
    }