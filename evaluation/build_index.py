"""Build an isolated Qdrant index for FinanceBench evaluation."""

import os
from pathlib import Path


DOCUMENTS_DIR = (
    Path(__file__).resolve().parent
    / "datasets"
    / "documents"
)

COLLECTION_NAME = "pairrotly_eval_financebench_baseline"


def build_index() -> None:
    os.environ["QDRANT_COLLECTION_NAME"] = COLLECTION_NAME
    os.environ["QDRANT_URL"] = "http://localhost:6333"
    os.environ["OLLAMA_BASE_URL"] = "http://localhost:11434"

    from pairrotly.indexing.loader import load_documents
    from pairrotly.indexing.chunker import chunk_documents
    from pairrotly.indexing.embedder import embed_documents
    from pairrotly.vector_store.qdrant_store import replace_collection

    print("Loading FinanceBench documents...")
    documents = load_documents(DOCUMENTS_DIR)
    print(f"Loaded pages: {len(documents)}")

    print("Chunking documents...")
    chunks = chunk_documents(documents)
    print(f"Created chunks: {len(chunks)}")

    print("Generating dense embeddings...")
    embeddings = embed_documents(chunks)

    print("Building Qdrant collection...")
    replace_collection(chunks, embeddings)

    print(f"Evaluation index ready: {COLLECTION_NAME}")


if __name__ == "__main__":
    build_index()