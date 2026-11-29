"""Integration tests for Ollama embedding generation."""

import numpy as np
from langchain_core.documents import Document

from pairrotly.indexing.embedder import embed_documents, embed_query


def test_ollama_embeddings() -> None:
    """Verify embedding generation with the configured Ollama model."""
    query = "Sample query for embedding testing."

    chunks = [
        Document(page_content="First sample document for testing."),
        Document(page_content="Second sample document for testing."),
    ]

    query_embedding = embed_query(query)
    document_embeddings = embed_documents(chunks)

    assert query_embedding.shape[0] == 1
    assert document_embeddings.shape[0] == len(chunks)
    assert query_embedding.shape[1] == document_embeddings.shape[1] > 0

    assert query_embedding.dtype == np.float32
    assert document_embeddings.dtype == np.float32

    assert np.isfinite(query_embedding).all()
    assert np.isfinite(document_embeddings).all()

    np.testing.assert_allclose(
        np.linalg.norm(query_embedding, axis=1),
        1.0,
        atol=1e-5,
    )

    np.testing.assert_allclose(
        np.linalg.norm(document_embeddings, axis=1),
        1.0,
        atol=1e-5,
    )