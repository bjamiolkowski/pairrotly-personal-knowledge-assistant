"""Unit tests for embedding generation and L2 normalization."""

from unittest.mock import Mock, call

import numpy as np
import pytest
from langchain_core.documents import Document

from pairrotly.indexing import embedder


def test_embed_query(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_model = Mock()
    mock_model.embed_query.return_value = [3.0, 4.0]

    monkeypatch.setattr(
        embedder,
        "create_embedding_model",
        lambda: mock_model,
    )

    embedding = embedder.embed_query("  Sample query  ")

    mock_model.embed_query.assert_called_once_with("Sample query")
    mock_model.embed_documents.assert_not_called()

    assert embedding.shape == (1, 2)
    assert embedding.dtype == np.float32

    np.testing.assert_allclose(
        embedding,
        [[0.6, 0.8]],
        atol=1e-6,
    )


def test_embed_query_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="empty text"):
        embedder.embed_query("   ")


def test_embed_documents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [
        Document(page_content="First chunk"),
        Document(page_content="Second chunk"),
    ]

    mock_model = Mock()
    mock_model.embed_documents.return_value = [
        [3.0, 4.0],
        [0.0, 5.0],
    ]

    monkeypatch.setattr(
        embedder,
        "create_embedding_model",
        lambda: mock_model,
    )

    embeddings = embedder.embed_documents(chunks)

    mock_model.embed_documents.assert_called_once_with(
        ["First chunk", "Second chunk"]
    )
    mock_model.embed_query.assert_not_called()

    assert embeddings.shape == (2, 2)
    assert embeddings.dtype == np.float32

    np.testing.assert_allclose(
        embeddings,
        [[0.6, 0.8], [0.0, 1.0]],
        atol=1e-6,
    )


def test_embed_documents_batching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [
        Document(page_content=f"Chunk {index}")
        for index in range(5)
    ]

    mock_model = Mock()
    mock_model.embed_documents.side_effect = [
        [[3.0, 4.0], [0.0, 5.0]],
        [[5.0, 0.0], [3.0, 4.0]],
        [[0.0, 5.0]],
    ]

    monkeypatch.setattr(
        embedder,
        "create_embedding_model",
        lambda: mock_model,
    )

    embeddings = embedder.embed_documents(
        chunks,
        batch_size=2,
    )

    assert mock_model.embed_documents.call_args_list == [
        call(["Chunk 0", "Chunk 1"]),
        call(["Chunk 2", "Chunk 3"]),
        call(["Chunk 4"]),
    ]

    assert embeddings.shape == (5, 2)
    assert embeddings.dtype == np.float32

    np.testing.assert_allclose(
        embeddings,
        [
            [0.6, 0.8],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.6, 0.8],
            [0.0, 1.0],
        ],
        atol=1e-6,
    )


def test_embed_documents_rejects_empty_chunks() -> None:
    with pytest.raises(ValueError, match="empty chunk list"):
        embedder.embed_documents([])


def test_embed_documents_rejects_blank_chunk() -> None:
    chunks = [
        Document(page_content="Valid content"),
        Document(page_content="   "),
    ]

    with pytest.raises(ValueError, match="non-empty text"):
        embedder.embed_documents(chunks)


@pytest.mark.parametrize("batch_size", [0, -1])
def test_embed_documents_rejects_invalid_batch_size(
    batch_size: int,
) -> None:
    chunks = [Document(page_content="Sample content")]

    with pytest.raises(ValueError, match="Batch size must be positive"):
        embedder.embed_documents(
            chunks,
            batch_size=batch_size,
        )


def test_embed_documents_rejects_mismatched_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [
        Document(page_content="First chunk"),
        Document(page_content="Second chunk"),
    ]

    mock_model = Mock()
    mock_model.embed_documents.return_value = [[1.0, 2.0]]

    monkeypatch.setattr(
        embedder,
        "create_embedding_model",
        lambda: mock_model,
    )

    with pytest.raises(ValueError, match="Embedding count"):
        embedder.embed_documents(chunks)


def test_normalize_embeddings() -> None:
    vectors = [
        [3.0, 4.0],
        [0.0, 5.0],
        [-5.0, 0.0],
    ]

    embeddings = embedder.normalize_embeddings(vectors)

    assert embeddings.shape == (3, 2)
    assert embeddings.dtype == np.float32

    np.testing.assert_allclose(
        embeddings,
        [
            [0.6, 0.8],
            [0.0, 1.0],
            [-1.0, 0.0],
        ],
        atol=1e-6,
    )

    np.testing.assert_allclose(
        np.linalg.norm(embeddings, axis=1),
        np.ones(3),
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "vectors",
    [
        [[0.0, 0.0]],
        [[float("nan"), 1.0]],
        [[float("inf"), 1.0]],
        [[float("-inf"), 1.0]],
    ],
)
def test_normalize_embeddings_rejects_invalid_vectors(
    vectors: list[list[float]],
) -> None:
    with pytest.raises(ValueError):
        embedder.normalize_embeddings(vectors)


@pytest.mark.parametrize(
    "vectors",
    [
        [],
        [[]],
        [[], []],
    ],
)
def test_normalize_embeddings_rejects_invalid_shape(
    vectors: list[list[float]],
) -> None:
    with pytest.raises(ValueError, match="invalid matrix"):
        embedder.normalize_embeddings(vectors)