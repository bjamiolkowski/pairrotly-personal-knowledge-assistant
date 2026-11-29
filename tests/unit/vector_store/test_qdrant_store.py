"""Unit tests for Qdrant vector storage and retrieval."""

from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID, uuid4

import numpy as np
import pytest
from langchain_core.documents import Document
from qdrant_client import models

from pairrotly.vector_store import qdrant_store


@pytest.fixture
def sparse_model(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Provide a mock sparse embedding model."""
    model = Mock()

    def passage_embed(texts: list[str]):
        return iter(
            SimpleNamespace(
                indices=np.array([10, 20]),
                values=np.array([0.5, 1.0], dtype=np.float32),
            )
            for _ in texts
        )

    model.passage_embed.side_effect = passage_embed

    model.query_embed.side_effect = lambda _: iter(
        [
            SimpleNamespace(
                indices=np.array([10, 20]),
                values=np.array([0.5, 1.0], dtype=np.float32),
            )
        ]
    )

    monkeypatch.setattr(
        qdrant_store,
        "get_sparse_embedding_model",
        lambda: model,
    )

    return model


@pytest.fixture
def qdrant_client(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Provide a mock Qdrant client."""
    client = Mock()

    client.get_aliases.return_value.aliases = []
    client.count.return_value.count = 1

    monkeypatch.setattr(
        qdrant_store,
        "create_qdrant_client",
        lambda: client,
    )

    monkeypatch.setattr(
        qdrant_store,
        "QDRANT_COLLECTION_NAME",
        "test_pairrotly",
    )

    return client


@pytest.fixture
def scored_point() -> models.ScoredPoint:
    """Provide a sample retrieved point."""
    return models.ScoredPoint(
        id=str(uuid4()),
        version=0,
        score=0.95,
        payload={
            "page_content": "Sample content.",
            "metadata": {
                "source": "document.pdf",
                "page": 0,
            },
        },
    )


def test_validate_embeddings() -> None:
    chunks = [Document(page_content="Sample content.")]
    embeddings = np.array([[0.6, 0.8]], dtype=np.float32)

    qdrant_store.validate_embeddings(chunks, embeddings)


def test_validate_embeddings_rejects_empty_chunks() -> None:
    embeddings = np.array([[0.6, 0.8]], dtype=np.float32)

    with pytest.raises(ValueError, match="empty chunk list"):
        qdrant_store.validate_embeddings([], embeddings)


@pytest.mark.parametrize(
    "embeddings",
    [
        np.array([], dtype=np.float32),
        np.empty((0, 2), dtype=np.float32),
        np.empty((1, 0), dtype=np.float32),
    ],
)
def test_validate_embeddings_rejects_invalid_shape(
    embeddings: np.ndarray,
) -> None:
    chunks = [Document(page_content="Sample content.")]

    with pytest.raises(ValueError, match="non-empty 2D array"):
        qdrant_store.validate_embeddings(chunks, embeddings)


def test_validate_embeddings_rejects_invalid_dtype() -> None:
    chunks = [Document(page_content="Sample content.")]
    embeddings = np.array([[0.6, 0.8]], dtype=np.float64)

    with pytest.raises(TypeError, match="float32"):
        qdrant_store.validate_embeddings(chunks, embeddings)


def test_validate_embeddings_rejects_mismatched_count() -> None:
    chunks = [
        Document(page_content="First chunk."),
        Document(page_content="Second chunk."),
    ]
    embeddings = np.array([[0.6, 0.8]], dtype=np.float32)

    with pytest.raises(ValueError, match="Embedding count"):
        qdrant_store.validate_embeddings(chunks, embeddings)


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_validate_embeddings_rejects_non_finite_values(
    value: float,
) -> None:
    chunks = [Document(page_content="Sample content.")]
    embeddings = np.array([[value, 1.0]], dtype=np.float32)

    with pytest.raises(ValueError, match="non-finite"):
        qdrant_store.validate_embeddings(chunks, embeddings)


def test_validate_embeddings_rejects_zero_vectors() -> None:
    chunks = [Document(page_content="Sample content.")]
    embeddings = np.array([[0.0, 0.0]], dtype=np.float32)

    with pytest.raises(ValueError, match="non-zero norms"):
        qdrant_store.validate_embeddings(chunks, embeddings)


def test_get_sparse_embedding_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_constructor = Mock()

    monkeypatch.setattr(
        qdrant_store,
        "SparseTextEmbedding",
        mock_constructor,
    )

    qdrant_store.get_sparse_embedding_model.cache_clear()

    try:
        first_model = qdrant_store.get_sparse_embedding_model()
        second_model = qdrant_store.get_sparse_embedding_model()

        assert first_model is second_model

        mock_constructor.assert_called_once_with(
            model_name=qdrant_store.SPARSE_EMBEDDING_MODEL,
        )
    finally:
        qdrant_store.get_sparse_embedding_model.cache_clear()


def test_build_points(sparse_model: Mock) -> None:
    chunks = [
        Document(
            page_content="Sample content.",
            metadata={"source": "document.pdf", "page": 0},
        ),
    ]
    embeddings = np.array([[0.6, 0.8]], dtype=np.float32)

    points = qdrant_store.build_points(chunks, embeddings)

    assert len(points) == 1

    point = points[0]

    assert isinstance(point, models.PointStruct)
    assert UUID(point.id).version == 4

    np.testing.assert_allclose(
        point.vector[qdrant_store.DENSE_VECTOR_NAME],
        [0.6, 0.8],
        atol=1e-6,
    )

    sparse_vector = point.vector[qdrant_store.SPARSE_VECTOR_NAME]

    assert isinstance(sparse_vector, models.SparseVector)
    assert sparse_vector.indices == [10, 20]
    assert sparse_vector.values == pytest.approx([0.5, 1.0])

    assert point.payload == {
        "page_content": "Sample content.",
        "metadata": {
            "source": "document.pdf",
            "page": 0,
        },
    }

    sparse_model.passage_embed.assert_called_once_with(
        ["Sample content."]
    )


def test_build_points_handles_empty_sparse_vector(
    sparse_model: Mock,
) -> None:
    chunks = [Document(page_content="...")]
    embeddings = np.array([[0.6, 0.8]], dtype=np.float32)

    sparse_model.passage_embed.side_effect = lambda _: iter(
        [
            SimpleNamespace(
                indices=np.array([], dtype=np.int64),
                values=np.array([], dtype=np.float32),
            )
        ]
    )

    points = qdrant_store.build_points(chunks, embeddings)

    assert len(points) == 1
    assert qdrant_store.DENSE_VECTOR_NAME in points[0].vector
    assert qdrant_store.SPARSE_VECTOR_NAME not in points[0].vector


@pytest.mark.parametrize(
    "existing_collection",
    [None, "old_collection"],
)
def test_replace_collection(
    qdrant_client: Mock,
    sparse_model: Mock,
    existing_collection: str | None,
) -> None:
    chunks = [Document(page_content="Sample content.")]
    embeddings = np.array([[0.6, 0.8]], dtype=np.float32)

    alias_name = qdrant_store.QDRANT_COLLECTION_NAME

    qdrant_client.get_aliases.return_value.aliases = (
        [
            models.AliasDescription(
                alias_name=alias_name,
                collection_name=existing_collection,
            )
        ]
        if existing_collection
        else []
    )

    qdrant_store.replace_collection(chunks, embeddings)

    qdrant_client.create_collection.assert_called_once()

    collection_args = (
        qdrant_client.create_collection.call_args.kwargs
    )
    collection_name = collection_args["collection_name"]

    dense_config = collection_args["vectors_config"][
        qdrant_store.DENSE_VECTOR_NAME
    ]
    sparse_config = collection_args["sparse_vectors_config"][
        qdrant_store.SPARSE_VECTOR_NAME
    ]

    assert collection_name.startswith(f"{alias_name}_")
    assert dense_config.size == 2
    assert dense_config.distance == models.Distance.COSINE
    assert sparse_config.modifier == models.Modifier.IDF

    qdrant_client.upload_points.assert_called_once()

    upload_args = qdrant_client.upload_points.call_args.kwargs

    assert upload_args["collection_name"] == collection_name
    assert len(upload_args["points"]) == 1
    assert upload_args["wait"] is True

    qdrant_client.count.assert_called_once_with(
        collection_name=collection_name,
        exact=True,
    )

    qdrant_client.update_collection_aliases.assert_called_once()

    operations = (
        qdrant_client.update_collection_aliases
        .call_args.kwargs["change_aliases_operations"]
    )

    if existing_collection:
        assert len(operations) == 2
        assert isinstance(
            operations[0],
            models.DeleteAliasOperation,
        )
        assert operations[0].delete_alias.alias_name == alias_name
    else:
        assert len(operations) == 1

    assert isinstance(operations[-1], models.CreateAliasOperation)
    assert operations[-1].create_alias.alias_name == alias_name
    assert operations[-1].create_alias.collection_name == collection_name

    qdrant_client.close.assert_called_once()


def test_replace_collection_rejects_incorrect_point_count(
    qdrant_client: Mock,
    sparse_model: Mock,
) -> None:
    chunks = [Document(page_content="Sample content.")]
    embeddings = np.array([[0.6, 0.8]], dtype=np.float32)

    qdrant_client.count.return_value.count = 0

    with pytest.raises(ValueError, match="Stored point count"):
        qdrant_store.replace_collection(chunks, embeddings)

    qdrant_client.update_collection_aliases.assert_not_called()
    qdrant_client.close.assert_called_once()


def test_replace_collection_handles_upload_failure(
    qdrant_client: Mock,
    sparse_model: Mock,
) -> None:
    chunks = [Document(page_content="Sample content.")]
    embeddings = np.array([[0.6, 0.8]], dtype=np.float32)

    qdrant_client.upload_points.side_effect = RuntimeError(
        "Upload failed"
    )

    with pytest.raises(RuntimeError, match="Upload failed"):
        qdrant_store.replace_collection(chunks, embeddings)

    qdrant_client.update_collection_aliases.assert_not_called()
    qdrant_client.close.assert_called_once()


def test_build_sparse_query(sparse_model: Mock) -> None:
    result = qdrant_store.build_sparse_query("Sample query")

    assert isinstance(result, models.SparseVector)
    assert result.indices == [10, 20]
    assert result.values == pytest.approx([0.5, 1.0])

    sparse_model.query_embed.assert_called_once_with(
        "Sample query"
    )


def test_points_to_documents(
    scored_point: models.ScoredPoint,
) -> None:
    results = qdrant_store.points_to_documents([scored_point])

    assert len(results) == 1

    document, score = results[0]

    assert isinstance(document, Document)
    assert document.id == str(scored_point.id)
    assert document.page_content == "Sample content."
    assert document.metadata == {
        "source": "document.pdf",
        "page": 0,
    }
    assert score == pytest.approx(0.95)


def test_search_vectors(
    qdrant_client: Mock,
    scored_point: models.ScoredPoint,
) -> None:
    qdrant_client.query_points.return_value.points = [scored_point]

    results = qdrant_store.search_vectors(
        query_vector=[0.6, 0.8],
        top_k=5,
    )

    assert len(results) == 1
    assert results[0][0].id == str(scored_point.id)
    assert results[0][1] == pytest.approx(0.95)

    qdrant_client.query_points.assert_called_once_with(
        collection_name=qdrant_store.QDRANT_COLLECTION_NAME,
        query=[0.6, 0.8],
        using=qdrant_store.DENSE_VECTOR_NAME,
        limit=5,
        with_payload=True,
        with_vectors=False,
    )

    qdrant_client.close.assert_called_once()


def test_search_sparse(
    qdrant_client: Mock,
    sparse_model: Mock,
    scored_point: models.ScoredPoint,
) -> None:
    qdrant_client.query_points.return_value.points = [scored_point]

    results = qdrant_store.search_sparse(
        query_text="Sample query",
        top_k=5,
    )

    assert len(results) == 1
    assert results[0][0].id == str(scored_point.id)

    qdrant_client.query_points.assert_called_once_with(
        collection_name=qdrant_store.QDRANT_COLLECTION_NAME,
        query=models.SparseVector(
            indices=[10, 20],
            values=[0.5, 1.0],
        ),
        using=qdrant_store.SPARSE_VECTOR_NAME,
        limit=5,
        with_payload=True,
        with_vectors=False,
    )

    qdrant_client.close.assert_called_once()


def test_search_sparse_handles_empty_query_vector(
    qdrant_client: Mock,
    sparse_model: Mock,
) -> None:
    sparse_model.query_embed.side_effect = lambda _: iter(
        [
            SimpleNamespace(
                indices=np.array([], dtype=np.int64),
                values=np.array([], dtype=np.float32),
            )
        ]
    )

    results = qdrant_store.search_sparse(
        query_text="...",
        top_k=5,
    )

    assert results == []

    qdrant_client.query_points.assert_not_called()


def test_search_hybrid(
    qdrant_client: Mock,
    sparse_model: Mock,
    scored_point: models.ScoredPoint,
) -> None:
    qdrant_client.query_points.return_value.points = [scored_point]

    results = qdrant_store.search_hybrid(
        query_text="Sample query",
        query_vector=[0.6, 0.8],
        top_k=5,
        dense_k=20,
        sparse_k=15,
        rrf_k=60,
    )

    assert len(results) == 1
    assert results[0][0].id == str(scored_point.id)

    qdrant_client.query_points.assert_called_once_with(
        collection_name=qdrant_store.QDRANT_COLLECTION_NAME,
        prefetch=[
            models.Prefetch(
                query=[0.6, 0.8],
                using=qdrant_store.DENSE_VECTOR_NAME,
                limit=20,
            ),
            models.Prefetch(
                query=models.SparseVector(
                    indices=[10, 20],
                    values=[0.5, 1.0],
                ),
                using=qdrant_store.SPARSE_VECTOR_NAME,
                limit=15,
            ),
        ],
        query=models.RrfQuery(
            rrf=models.Rrf(k=60),
        ),
        limit=5,
        with_payload=True,
        with_vectors=False,
    )

    qdrant_client.close.assert_called_once()


def test_search_hybrid_handles_empty_sparse_vector(
    qdrant_client: Mock,
    sparse_model: Mock,
    scored_point: models.ScoredPoint,
) -> None:
    sparse_model.query_embed.side_effect = lambda _: iter(
        [
            SimpleNamespace(
                indices=np.array([], dtype=np.int64),
                values=np.array([], dtype=np.float32),
            )
        ]
    )

    qdrant_client.query_points.return_value.points = [scored_point]

    results = qdrant_store.search_hybrid(
        query_text="...",
        query_vector=[0.6, 0.8],
        top_k=5,
        dense_k=20,
        sparse_k=20,
        rrf_k=60,
    )

    assert len(results) == 1

    query_args = qdrant_client.query_points.call_args.kwargs
    prefetch = query_args["prefetch"]

    assert len(prefetch) == 1
    assert prefetch[0].using == qdrant_store.DENSE_VECTOR_NAME

    qdrant_client.close.assert_called_once()


@pytest.mark.parametrize(
    ("search_function", "kwargs"),
    [
        (
            qdrant_store.search_vectors,
            {
                "query_vector": [0.6, 0.8],
                "top_k": 5,
            },
        ),
        (
            qdrant_store.search_sparse,
            {
                "query_text": "Sample query",
                "top_k": 5,
            },
        ),
        (
            qdrant_store.search_hybrid,
            {
                "query_text": "Sample query",
                "query_vector": [0.6, 0.8],
                "top_k": 5,
                "dense_k": 20,
                "sparse_k": 20,
                "rrf_k": 60,
            },
        ),
    ],
)
def test_search_closes_client_on_failure(
    qdrant_client: Mock,
    sparse_model: Mock,
    search_function,
    kwargs: dict,
) -> None:
    qdrant_client.query_points.side_effect = RuntimeError(
        "Search failed"
    )

    with pytest.raises(RuntimeError, match="Search failed"):
        search_function(**kwargs)

    qdrant_client.close.assert_called_once()