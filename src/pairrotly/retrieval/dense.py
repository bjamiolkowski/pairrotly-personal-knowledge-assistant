"""Retrieve document chunks using dense vector similarity search."""

from langchain_core.documents import Document

from pairrotly.config import DENSE_TOP_K
from pairrotly.indexing.embedder import embed_query
from pairrotly.vector_store.qdrant_store import search_vectors


def dense_search(
    query: str,
    top_k: int = DENSE_TOP_K,
) -> list[tuple[Document, float]]:
    """Retrieve documents ranked by cosine similarity."""
    query = query.strip()

    if not query:
        raise ValueError("Query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    query_embedding = embed_query(query)

    return search_vectors(
        query_vector=query_embedding[0].tolist(),
        top_k=top_k,
    )