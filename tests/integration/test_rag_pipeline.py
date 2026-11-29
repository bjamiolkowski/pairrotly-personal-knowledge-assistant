"""End-to-end integration test for the RAG pipeline using local models."""

import os
from pathlib import Path
from uuid import uuid4

import pytest

from pairrotly.config import GENERATION_MODEL
from pairrotly.generation.providers import build_chat_model
from pairrotly.indexing import knowledge_base
from pairrotly.orchestration.pipeline import RAGPipeline
from pairrotly.post_retrieval.reranking import build_reranker
from pairrotly.vector_store import qdrant_store


@pytest.mark.skipif(
    os.getenv("RUN_RAG_E2E") != "1",
    reason="Requires Qdrant, Ollama, FastEmbed, and a cross-encoder model.",
)
def test_rag_pipeline_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify indexing, retrieval, reranking, and grounded generation."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    sample_documents = {
        "deployment.txt": (
            "The codename of the test deployment is Blue Finch."
        ),
        "documentation.txt": (
            "The system documentation describes configuration "
            "and installation procedures."
        ),
        "maintenance.txt": (
            "System maintenance includes regular backups "
            "and software updates."
        ),
    }

    for filename, content in sample_documents.items():
        (data_dir / filename).write_text(
            content,
            encoding="utf-8",
        )

    alias_name = f"test_pairrotly_e2e_{uuid4().hex}"

    monkeypatch.setattr(
        knowledge_base,
        "DATA_DIR",
        data_dir,
    )

    monkeypatch.setattr(
        qdrant_store,
        "QDRANT_COLLECTION_NAME",
        alias_name,
    )

    client = qdrant_store.create_qdrant_client()

    try:
        knowledge_base.rebuild_knowledge_base()

        stored_count = client.count(
            collection_name=alias_name,
            exact=True,
        ).count

        assert stored_count == len(sample_documents)

        llm = build_chat_model(
            provider="ollama",
            model=GENERATION_MODEL,
        )

        reranker = build_reranker()

        pipeline = RAGPipeline(
            llm=llm,
            reranker=reranker,
            model_name=GENERATION_MODEL,
            candidate_k=3,
            top_k=3,
        )

        answer = pipeline.answer(
            "What is the codename of the test deployment?"
        )

        assert answer.strip()
        assert "blue finch" in answer.casefold()

    finally:
        try:
            collections = client.get_collections().collections

            for collection in collections:
                if collection.name.startswith(f"{alias_name}_"):
                    client.delete_collection(collection.name)
        finally:
            client.close()