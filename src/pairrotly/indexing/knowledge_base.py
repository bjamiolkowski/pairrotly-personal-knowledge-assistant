"""Build the knowledge base by processing documents and storing their embeddings."""

from pairrotly.config import DATA_DIR
from pairrotly.indexing.chunker import chunk_documents
from pairrotly.indexing.embedder import embed_documents
from pairrotly.indexing.loader import load_documents
from pairrotly.vector_store.qdrant_store import replace_collection


def rebuild_knowledge_base() -> None:
    """Load, chunk, embed, and store documents in the vector database."""
    documents = load_documents(DATA_DIR)

    chunks = chunk_documents(documents)

    if not chunks:
        raise ValueError("No chunks were created from the documents.")

    embeddings = embed_documents(chunks)

    replace_collection(chunks, embeddings)


if __name__ == "__main__":
    print("Building knowledge base...")
    rebuild_knowledge_base()
    print("Knowledge base rebuilt successfully.")