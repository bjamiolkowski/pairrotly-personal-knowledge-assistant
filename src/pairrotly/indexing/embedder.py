"""Convert document chunks and user queries into numerical vectors using Ollama."""

from time import sleep
import numpy as np
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

from pairrotly.config import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MODEL,
    OLLAMA_BASE_URL,
)


def create_embedding_model() -> OllamaEmbeddings:
    """Create the configured Ollama embedding model."""
    return OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_BASE_URL,
    )


def normalize_embeddings(vectors: list[list[float]]) -> np.ndarray:
    """Validate and L2-normalize embedding vectors."""
    embeddings = np.asarray(vectors, dtype=np.float32)

    if (
        embeddings.ndim != 2
        or embeddings.shape[0] == 0
        or embeddings.shape[1] == 0
    ):
        raise ValueError("Embedding model returned an invalid matrix.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embedding vectors contain non-finite values.")

    norms = np.linalg.norm(
        embeddings.astype(np.float64),
        axis=1,
        keepdims=True,
    )

    if np.any(norms == 0):
        raise ValueError("Embedding vectors must have non-zero norms.")

    return (embeddings / norms).astype(np.float32)


def embed_query(text: str) -> np.ndarray:
    """Generate a normalized embedding matrix for a single query."""
    text = text.strip()

    if not text:
        raise ValueError("Cannot generate an embedding for empty text.")

    embedding_model = create_embedding_model()
    vector = embedding_model.embed_query(text)

    return normalize_embeddings([vector])


def embed_documents(
    chunks: list[Document],
    batch_size: int = EMBEDDING_BATCH_SIZE,
) -> np.ndarray:
    """Generate normalized embeddings for document chunks."""
    if not chunks:
        raise ValueError(
            "Cannot generate embeddings from an empty chunk list."
        )

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    texts = [chunk.page_content.strip() for chunk in chunks]

    if any(not text for text in texts):
        raise ValueError("Document chunks must contain non-empty text.")

    embedding_model = create_embedding_model()
    vectors: list[list[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        batch_vectors = embedding_model.embed_documents(batch)

        if len(batch_vectors) != len(batch):
            raise ValueError(
                "Embedding count does not match the batch size."
            )

        vectors.extend(batch_vectors)

        if start % (batch_size * 100) == 0:
            print(f"Embedded {len(vectors)}/{len(texts)} chunks")

        sleep(0.5)

    return normalize_embeddings(vectors)