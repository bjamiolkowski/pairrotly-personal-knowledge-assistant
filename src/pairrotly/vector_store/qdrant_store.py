"""Manage dense and sparse vector storage and retrieval in Qdrant."""

from functools import lru_cache
from uuid import uuid4

import numpy as np
from fastembed import SparseTextEmbedding
from langchain_core.documents import Document
from qdrant_client import QdrantClient, models

from pairrotly.config import (
    QDRANT_COLLECTION_NAME,
    QDRANT_URL,
    SPARSE_EMBEDDING_MODEL,
)


DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


def create_qdrant_client() -> QdrantClient:
    """Create the configured Qdrant client."""
    return QdrantClient(url=QDRANT_URL)


@lru_cache(maxsize=1)
def get_sparse_embedding_model() -> SparseTextEmbedding:
    """Load and reuse the configured sparse embedding model."""
    return SparseTextEmbedding(
        model_name=SPARSE_EMBEDDING_MODEL,
    )


def validate_embeddings(
    chunks: list[Document],
    embeddings: np.ndarray,
) -> None:
    """Validate dense embeddings before storing them in Qdrant."""
    if not chunks:
        raise ValueError("Cannot store an empty chunk list.")

    if embeddings.ndim != 2 or 0 in embeddings.shape:
        raise ValueError("Embeddings must be a non-empty 2D array.")

    if embeddings.dtype != np.float32:
        raise TypeError("Embeddings must have dtype float32.")

    if len(chunks) != embeddings.shape[0]:
        raise ValueError("Embedding count does not match the chunk count.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embedding vectors contain non-finite values.")

    if np.any(np.linalg.norm(embeddings.astype(np.float64), axis=1) == 0):
        raise ValueError("Embedding vectors must have non-zero norms.")


def build_points(
    chunks: list[Document],
    embeddings: np.ndarray,
) -> list[models.PointStruct]:
    """Combine dense embeddings, sparse embeddings, and document metadata."""
    sparse_model = get_sparse_embedding_model()

    sparse_embeddings = sparse_model.passage_embed(
        [chunk.page_content for chunk in chunks]
    )

    points: list[models.PointStruct] = []

    for chunk, dense_vector, sparse_vector in zip(
        chunks,
        embeddings,
        sparse_embeddings,
        strict=True,
    ):
        vectors = {
            DENSE_VECTOR_NAME: dense_vector.tolist(),
        }

        if len(sparse_vector.indices) > 0:
            vectors[SPARSE_VECTOR_NAME] = models.SparseVector(
                indices=sparse_vector.indices.tolist(),
                values=sparse_vector.values.tolist(),
            )

        points.append(
            models.PointStruct(
                id=str(uuid4()),
                vector=vectors,
                payload={
                    "page_content": chunk.page_content,
                    "metadata": chunk.metadata,
                },
            )
        )

    return points


def replace_collection(
    chunks: list[Document],
    embeddings: np.ndarray,
) -> None:
    """Build a collection and atomically switch the active alias."""
    validate_embeddings(chunks, embeddings)
    points = build_points(chunks, embeddings)

    client = create_qdrant_client()
    collection_name = f"{QDRANT_COLLECTION_NAME}_{uuid4().hex}"

    try:
        existing_aliases = {
            alias.alias_name: alias.collection_name
            for alias in client.get_aliases().aliases
        }

        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=embeddings.shape[1],
                    distance=models.Distance.COSINE,
                ),
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                ),
            },
        )

        client.upload_points(
            collection_name=collection_name,
            points=points,
            wait=True,
        )

        stored_count = client.count(
            collection_name=collection_name,
            exact=True,
        ).count

        if stored_count != len(chunks):
            raise ValueError(
                "Stored point count does not match the chunk count."
            )

        alias_operations = []

        if QDRANT_COLLECTION_NAME in existing_aliases:
            alias_operations.append(
                models.DeleteAliasOperation(
                    delete_alias=models.DeleteAlias(
                        alias_name=QDRANT_COLLECTION_NAME,
                    ),
                )
            )

        alias_operations.append(
            models.CreateAliasOperation(
                create_alias=models.CreateAlias(
                    collection_name=collection_name,
                    alias_name=QDRANT_COLLECTION_NAME,
                ),
            )
        )

        client.update_collection_aliases(
            change_aliases_operations=alias_operations,
        )

    finally:
        client.close()


def build_sparse_query(query: str) -> models.SparseVector:
    """Generate a sparse BM25 representation of a query."""
    sparse_model = get_sparse_embedding_model()
    embedding = next(sparse_model.query_embed(query))

    return models.SparseVector(
        indices=embedding.indices.tolist(),
        values=embedding.values.tolist(),
    )


def points_to_documents(
    points: list[models.ScoredPoint],
) -> list[tuple[Document, float]]:
    """Convert retrieved Qdrant points into scored documents."""
    results: list[tuple[Document, float]] = []

    for point in points:
        payload = point.payload or {}

        document = Document(
            id=str(point.id),
            page_content=payload["page_content"],
            metadata=payload.get("metadata", {}),
        )

        results.append((document, float(point.score)))

    return results


def search_vectors(
    query_vector: list[float],
    top_k: int,
) -> list[tuple[Document, float]]:
    """Retrieve documents using dense vector similarity."""
    client = create_qdrant_client()

    try:
        results = client.query_points(
            collection_name=QDRANT_COLLECTION_NAME,
            query=query_vector,
            using=DENSE_VECTOR_NAME,
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )

        return points_to_documents(results.points)

    finally:
        client.close()


def search_sparse(
    query_text: str,
    top_k: int,
) -> list[tuple[Document, float]]:
    """Retrieve documents using sparse BM25 similarity."""
    sparse_query = build_sparse_query(query_text)

    if not sparse_query.indices:
        return []

    client = create_qdrant_client()

    try:
        results = client.query_points(
            collection_name=QDRANT_COLLECTION_NAME,
            query=sparse_query,
            using=SPARSE_VECTOR_NAME,
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )

        return points_to_documents(results.points)

    finally:
        client.close()


def search_hybrid(
    query_text: str,
    query_vector: list[float],
    top_k: int,
    dense_k: int,
    sparse_k: int,
    rrf_k: int,
) -> list[tuple[Document, float]]:
    """Combine dense and sparse rankings using Qdrant RRF."""
    sparse_query = build_sparse_query(query_text)

    prefetch = [
        models.Prefetch(
            query=query_vector,
            using=DENSE_VECTOR_NAME,
            limit=dense_k,
        ),
    ]

    if sparse_query.indices:
        prefetch.append(
            models.Prefetch(
                query=sparse_query,
                using=SPARSE_VECTOR_NAME,
                limit=sparse_k,
            )
        )

    client = create_qdrant_client()

    try:
        results = client.query_points(
            collection_name=QDRANT_COLLECTION_NAME,
            prefetch=prefetch,
            query=models.RrfQuery(
                rrf=models.Rrf(k=rrf_k),
            ),
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )

        return points_to_documents(results.points)

    finally:
        client.close()