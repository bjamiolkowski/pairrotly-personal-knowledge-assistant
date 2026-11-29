"""Retrieve document chunks using BM25 sparse search."""

from langchain_core.documents import Document

from pairrotly.config import SPARSE_TOP_K
from pairrotly.vector_store.qdrant_store import search_sparse


def sparse_search(
    query: str,
    top_k: int = SPARSE_TOP_K,
) -> list[tuple[Document, float]]:
    """Retrieve documents ranked by BM25 relevance."""
    query = query.strip()

    if not query:
        raise ValueError("Query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    return search_sparse(
        query_text=query,
        top_k=top_k,
    )