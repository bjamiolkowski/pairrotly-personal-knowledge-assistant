"""Rerank retrieved documents using a cross-encoder."""

from pathlib import Path

import numpy as np
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from pairrotly.config import DEFAULT_RERANKER_MODEL, RERANK_TOP_K


def build_reranker(
    model_name: str = DEFAULT_RERANKER_MODEL,
) -> CrossEncoder:
    """Load a cross-encoder model for document reranking."""
    model_name = model_name.strip()

    if not model_name:
        raise ValueError("Model name cannot be empty.")

    return CrossEncoder(model_name)


def rerank_documents(
    query: str,
    documents: list[Document],
    reranker: CrossEncoder,
    top_k: int = RERANK_TOP_K,
) -> list[Document]:
    """Return documents ranked by content and source relevance."""
    query = query.strip()

    if not query:
        raise ValueError("Query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if not documents:
        return []

    pairs = []

    for document in documents:
        source = document.metadata.get("source")
        content = document.page_content

        if source:
            source_name = Path(source).stem.replace("_", " ")
            content = f"Source: {source_name}\n{content}"

        pairs.append((query, content))

    scores = np.asarray(reranker.predict(pairs))

    if scores.ndim != 1 or len(scores) != len(documents):
        raise ValueError(
            "Cross-encoder returned an unexpected number or shape of scores."
        )

    if not np.isfinite(scores).all():
        raise ValueError("Cross-encoder returned non-finite scores.")

    ranked = sorted(
        zip(documents, scores, strict=True),
        key=lambda item: float(item[1]),
        reverse=True,
    )

    return [document for document, _ in ranked[:top_k]]