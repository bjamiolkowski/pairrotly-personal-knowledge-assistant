"""Integration tests for Qdrant vector storage and retrieval."""

from collections.abc import Iterator
from uuid import uuid4

import numpy as np
import pytest
from langchain_core.documents import Document
from qdrant_client import QdrantClient, models

from pairrotly.vector_store import qdrant_store


@pytest.fixture
def test_collection(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[QdrantClient, str]]:
    """Provide an isolated Qdrant collection for each test."""
    alias_name = f"test_pairrotly_{uuid4().hex}"

    monkeypatch.setattr(
        qdrant_store,
        "QDRANT_COLLECTION_NAME",
        alias_name,
    )

    client = qdrant_store.create_qdrant_client()

    try:
        yield client, alias_name
    finally:
        try:
            collections = client.get_collections().collections

            for collection in collections:
                if collection.name.startswith(f"{alias_name}_"):
                    client.delete_collection(collection.name)
        finally:
            client.close()


@pytest.fixture
def indexed_documents(
    test_collection: tuple[QdrantClient, str],
) -> list[Document]:
    """Store sample documents with controlled dense embeddings."""
    chunks = [
        Document(
            page_content="Python programming and software development.",
            metadata={"source": "programming.txt"},
        ),
        Document(
            page_content="Astronomy explores stars and distant galaxies.",
            metadata={"source": "astronomy.txt"},
        ),
        Document(
            page_content="Gardening involves growing plants and flowers.",
            metadata={"source": "gardening.txt"},
        ),
    ]

    embeddings = np.array(
        [
            [1.0, 0.0],
            [0.6, 0.8],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )

    qdrant_store.replace_collection(chunks, embeddings)

    return chunks


def test_store_document_embeddings(
    test_collection: tuple[QdrantClient, str],
) -> None:
    client, alias_name = test_collection

    chunks = [
        Document(
            page_content="First sample document.",
            metadata={"source": "first.pdf", "page": 0},
        ),
        Document(
            page_content="Second sample document.",
            metadata={"source": "second.pdf", "page": 1},
        ),
    ]

    embeddings = np.array(
        [[0.6, 0.8], [0.0, 1.0]],
        dtype=np.float32,
    )

    qdrant_store.replace_collection(chunks, embeddings)

    assert client.count(
        collection_name=alias_name,
        exact=True,
    ).count == 2

    points, _ = client.scroll(
        collection_name=alias_name,
        limit=10,
        with_payload=True,
        with_vectors=True,
    )

    stored_points = {
        point.payload["page_content"]: point
        for point in points
    }

    assert len(stored_points) == 2

    for chunk, embedding in zip(chunks, embeddings, strict=True):
        point = stored_points[chunk.page_content]

        assert point.payload["metadata"] == chunk.metadata

        dense_vector = point.vector[
            qdrant_store.DENSE_VECTOR_NAME
        ]
        sparse_vector = point.vector[
            qdrant_store.SPARSE_VECTOR_NAME
        ]

        np.testing.assert_allclose(
            dense_vector,
            embedding,
            atol=1e-6,
        )

        assert isinstance(sparse_vector, models.SparseVector)
        assert len(sparse_vector.indices) > 0
        assert len(sparse_vector.indices) == len(sparse_vector.values)
        assert np.isfinite(sparse_vector.values).all()


def test_replace_existing_collection(
    test_collection: tuple[QdrantClient, str],
) -> None:
    client, alias_name = test_collection

    initial_chunks = [
        Document(page_content="Initial sample content."),
    ]
    initial_embeddings = np.array(
        [[0.6, 0.8]],
        dtype=np.float32,
    )

    qdrant_store.replace_collection(
        initial_chunks,
        initial_embeddings,
    )

    initial_collection = next(
        alias.collection_name
        for alias in client.get_aliases().aliases
        if alias.alias_name == alias_name
    )

    updated_chunks = [
        Document(page_content="Updated sample content."),
    ]
    updated_embeddings = np.array(
        [[0.0, 1.0]],
        dtype=np.float32,
    )

    qdrant_store.replace_collection(
        updated_chunks,
        updated_embeddings,
    )

    updated_collection = next(
        alias.collection_name
        for alias in client.get_aliases().aliases
        if alias.alias_name == alias_name
    )

    assert updated_collection != initial_collection

    assert client.count(
        collection_name=alias_name,
        exact=True,
    ).count == 1

    points, _ = client.scroll(
        collection_name=alias_name,
        limit=10,
        with_payload=True,
    )

    assert len(points) == 1
    assert points[0].payload["page_content"] == (
        "Updated sample content."
    )

    assert client.collection_exists(initial_collection)


def test_search_vectors(
    indexed_documents: list[Document],
) -> None:
    results = qdrant_store.search_vectors(
        query_vector=[1.0, 0.0],
        top_k=2,
    )

    assert len(results) == 2

    first_document, first_score = results[0]
    second_document, second_score = results[1]

    assert isinstance(first_document, Document)
    assert first_document.id is not None

    assert first_document.page_content == (
        indexed_documents[0].page_content
    )
    assert first_document.metadata == indexed_documents[0].metadata

    assert second_document.page_content == (
        indexed_documents[1].page_content
    )

    assert first_score == pytest.approx(1.0, abs=1e-6)
    assert second_score == pytest.approx(0.6, abs=1e-6)


def test_search_sparse(
    indexed_documents: list[Document],
) -> None:
    results = qdrant_store.search_sparse(
        query_text="astronomy galaxies",
        top_k=3,
    )

    assert len(results) == 1

    document, score = results[0]

    assert isinstance(document, Document)
    assert document.id is not None
    assert document.page_content == indexed_documents[1].page_content
    assert document.metadata == indexed_documents[1].metadata
    assert score > 0


def test_search_hybrid(
    indexed_documents: list[Document],
) -> None:
    results = qdrant_store.search_hybrid(
        query_text="astronomy galaxies",
        query_vector=[1.0, 0.0],
        top_k=2,
        dense_k=3,
        sparse_k=3,
        rrf_k=60,
    )

    assert len(results) == 2

    first_document, first_score = results[0]
    second_document, second_score = results[1]

    assert isinstance(first_document, Document)
    assert first_document.id is not None

    assert first_document.page_content == (
        indexed_documents[1].page_content
    )
    assert first_document.metadata == indexed_documents[1].metadata

    assert second_document.page_content == (
        indexed_documents[0].page_content
    )

    assert first_score > second_score > 0


def test_search_sparse_without_matches(
    indexed_documents: list[Document],
) -> None:
    results = qdrant_store.search_sparse(
        query_text="volcano earthquake",
        top_k=3,
    )

    assert results == []