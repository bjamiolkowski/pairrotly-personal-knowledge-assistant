"""Combine dense and sparse retrieval using reciprocal rank fusion."""

from langchain_core.documents import Document

from pairrotly.config import (
    DENSE_TOP_K,
    HYBRID_TOP_K,
    RRF_K,
    SPARSE_TOP_K,
)
from pairrotly.indexing.embedder import embed_query
from pairrotly.vector_store.qdrant_store import search_hybrid


def hybrid_search(
    query: str,
    top_k: int = HYBRID_TOP_K,
    dense_k: int = DENSE_TOP_K,
    sparse_k: int = SPARSE_TOP_K,
    rrf_k: int = RRF_K,
) -> list[tuple[Document, float]]:
    """Retrieve documents ranked by reciprocal rank fusion."""
    query = query.strip()

    if not query:
        raise ValueError("Query cannot be empty.")

    if min(top_k, dense_k, sparse_k, rrf_k) <= 0:
        raise ValueError("Retrieval parameters must be greater than zero.")

    query_embedding = embed_query(query)

    return search_hybrid(
        query_text=query,
        query_vector=query_embedding[0].tolist(),
        top_k=top_k,
        dense_k=dense_k,
        sparse_k=sparse_k,
        rrf_k=rrf_k,
    )