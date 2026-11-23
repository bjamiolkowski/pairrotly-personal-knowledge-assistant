"""End-to-end integration test for the RAG pipeline using local models."""

import os

import pytest
from langchain_core.documents import Document
from langchain_ollama import ChatOllama

from src.config import OLLAMA_BASE_URL
from parrotly.indexing.embedder import build_embeddings
from parrotly.indexing.knowledge_base import build_faiss_index
from parrotly.orchestration.pipeline import RAGPipeline
from parrotly.post_retrieval.reranking import build_reranker


@pytest.mark.skipif(
    os.getenv("RUN_RAG_E2E") != "1",
    reason="Requires Ollama and a local cross-encoder model.",
)
def test_rag_pipeline_end_to_end():
    """Verify the full RAG flow using real embeddings and LLMs."""
    documents = [
        Document(
            page_content=(
                "The codename of the Parrotly test deployment "
                "is Blue Finch."
            ),
            metadata={"source": "deployment.txt"},
        ),
        Document(
            page_content=(
                "Parrotly uses FAISS for dense semantic retrieval."
            ),
            metadata={"source": "retrieval.txt"},
        ),
        Document(
            page_content=(
                "Parrotly uses BM25 for sparse keyword retrieval."
            ),
            metadata={"source": "search.txt"},
        ),
    ]

    embeddings = build_embeddings(documents)
    index = build_faiss_index(embeddings)

    llm = ChatOllama(
        model="llama3.1:8b",
        base_url=OLLAMA_BASE_URL,
        temperature=0,
    )

    reranker = build_reranker()

    pipeline = RAGPipeline(
        index=index,
        chunks=documents,
        llm=llm,
        reranker=reranker,
        model_name="llama3.1:8b",
        candidate_k=3,
        top_k=3,
    )

    answer = pipeline.answer(
        "What is the codename of the Parrotly test deployment?"
    )

    assert "blue finch" in answer.lower()