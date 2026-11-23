"""Unit tests for RAG pipeline orchestration."""

from unittest.mock import Mock

import faiss
import numpy as np
import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import HumanMessage

import parrotly.orchestration.pipeline as pipeline_module
from parrotly.orchestration.pipeline import NO_CONTEXT_RESPONSE, RAGPipeline


@pytest.fixture
def components():
    """Create matching FAISS index and document chunks."""
    chunks = [
        Document(page_content="Apple revenue in 2023"),
        Document(page_content="Microsoft cloud services"),
        Document(page_content="Python programming basics"),
    ]

    index = faiss.IndexFlatIP(3)
    index.add(np.eye(3, dtype=np.float32))

    return index, chunks


@pytest.fixture
def rag(components):
    """Initialize a pipeline without loading real models."""
    index, chunks = components

    return RAGPipeline(
        index=index,
        chunks=chunks,
        llm=FakeListChatModel(responses=["Test response"]),
        reranker=Mock(),
        model_name="test-model",
        candidate_k=3,
        top_k=2,
    )


def test_pipeline_builds_sparse_retriever(rag):
    assert len(rag.sparse_retriever.docs) == len(rag.chunks)
    assert [doc.id for doc in rag.sparse_retriever.docs] == [
        "0", "1", "2"
    ]


def test_retrieve_context_maps_and_reranks_documents(rag, monkeypatch):
    hybrid = Mock(return_value=[(2, 0.4), (0, 0.3)])
    rerank = Mock(return_value=[rag.chunks[0]])
    context_builder = Mock(return_value="[1]\nApple revenue in 2023")

    monkeypatch.setattr(pipeline_module, "hybrid_search", hybrid)
    monkeypatch.setattr(pipeline_module, "rerank_documents", rerank)
    monkeypatch.setattr(pipeline_module, "build_context", context_builder)

    context, count = rag._retrieve_context("Apple revenue")

    assert count == 2
    assert context == "[1]\nApple revenue in 2023"

    assert rerank.call_args.kwargs["documents"] == [
        rag.chunks[2],
        rag.chunks[0],
    ]
    assert rerank.call_args.kwargs["top_k"] == 2

    context_builder.assert_called_once_with(
        documents=[rag.chunks[0]],
        max_chars=12000,
    )
    hybrid.assert_called_once()


def test_answer_rewrites_query_once(rag, monkeypatch):
    history = [HumanMessage(content="Apple revenue in 2023?")]

    rewrite = Mock(return_value="Apple revenue in 2024")
    retrieve = Mock(return_value=("[1]\nRevenue data", 2))
    generate = Mock(return_value="Revenue increased. [1]")
    log = Mock()

    monkeypatch.setattr(pipeline_module, "rewrite_query", rewrite)
    monkeypatch.setattr(rag, "_retrieve_context", retrieve)
    monkeypatch.setattr(pipeline_module, "generate_answer", generate)
    monkeypatch.setattr(pipeline_module, "log_rag_metrics", log)

    result = rag.answer("And in 2024?", chat_history=history)

    assert result == "Revenue increased. [1]"

    rewrite.assert_called_once_with(
        query="And in 2024?",
        llm=rag.llm,
        chat_history=history,
    )
    retrieve.assert_called_once_with("Apple revenue in 2024")

    generate.assert_called_once_with(
        query="And in 2024?",
        context="[1]\nRevenue data",
        llm=rag.llm,
        chat_history=history,
    )

    metrics = log.call_args.args[0]
    assert metrics.operation == "answer"
    assert metrics.retrieved_documents == 2
    assert metrics.latency_ms >= 0


def test_answer_without_context_skips_generation(rag, monkeypatch):
    monkeypatch.setattr(
        pipeline_module, "rewrite_query", Mock(return_value="query")
    )
    monkeypatch.setattr(
        rag, "_retrieve_context", Mock(return_value=("", 0))
    )

    generate = Mock()
    log = Mock()

    monkeypatch.setattr(pipeline_module, "generate_answer", generate)
    monkeypatch.setattr(pipeline_module, "log_rag_metrics", log)

    result = rag.answer("Question?")

    assert result == NO_CONTEXT_RESPONSE
    generate.assert_not_called()
    log.assert_called_once()


def test_stream_generates_chunks_and_logs_after_completion(
    rag, monkeypatch
):
    monkeypatch.setattr(
        pipeline_module, "rewrite_query", Mock(return_value="query")
    )
    monkeypatch.setattr(
        rag, "_retrieve_context", Mock(return_value=("Context", 2))
    )

    generate = Mock(return_value=iter(["Hello", " world"]))
    log = Mock()

    monkeypatch.setattr(pipeline_module, "stream_answer", generate)
    monkeypatch.setattr(pipeline_module, "log_rag_metrics", log)

    stream = rag.stream("Question?")

    assert next(stream) == "Hello"
    log.assert_not_called()

    assert list(stream) == [" world"]

    generate.assert_called_once()
    log.assert_called_once()

    metrics = log.call_args.args[0]
    assert metrics.operation == "answer_stream"
    assert metrics.retrieved_documents == 2


def test_stream_without_context(rag, monkeypatch):
    monkeypatch.setattr(
        pipeline_module, "rewrite_query", Mock(return_value="query")
    )
    monkeypatch.setattr(
        rag, "_retrieve_context", Mock(return_value=("", 0))
    )

    generate = Mock()
    monkeypatch.setattr(pipeline_module, "stream_answer", generate)
    monkeypatch.setattr(
        pipeline_module, "log_rag_metrics", Mock()
    )

    assert list(rag.stream("Question?")) == [NO_CONTEXT_RESPONSE]
    generate.assert_not_called()


def test_summarize_uses_topic_without_rewriting(rag, monkeypatch):
    retrieve = Mock(return_value=("[1]\nFinancial results", 2))
    generate = Mock(return_value="Financial summary. [1]")
    rewrite = Mock()

    monkeypatch.setattr(rag, "_retrieve_context", retrieve)
    monkeypatch.setattr(pipeline_module, "generate_summary", generate)
    monkeypatch.setattr(pipeline_module, "rewrite_query", rewrite)
    monkeypatch.setattr(pipeline_module, "log_rag_metrics", Mock())

    result = rag.summarize("Financial results")

    assert result == "Financial summary. [1]"
    retrieve.assert_called_once_with("Financial results")

    generate.assert_called_once_with(
        topic="Financial results",
        context="[1]\nFinancial results",
        llm=rag.llm,
    )
    rewrite.assert_not_called()


def test_summarize_without_context(rag, monkeypatch):
    monkeypatch.setattr(
        rag, "_retrieve_context", Mock(return_value=("", 0))
    )

    generate = Mock()
    monkeypatch.setattr(pipeline_module, "generate_summary", generate)
    monkeypatch.setattr(pipeline_module, "log_rag_metrics", Mock())

    assert rag.summarize("Missing topic") == NO_CONTEXT_RESPONSE
    generate.assert_not_called()


def test_pipeline_rejects_index_chunk_mismatch(components):
    index, chunks = components

    with pytest.raises(ValueError, match="must match"):
        RAGPipeline(
            index=index,
            chunks=chunks[:2],
            llm=Mock(),
            reranker=Mock(),
            model_name="test-model",
        )


@pytest.mark.parametrize(
    "limits",
    [
        {"candidate_k": 0},
        {"top_k": 0},
        {"candidate_k": 1, "top_k": 2},
    ],
)
def test_pipeline_rejects_invalid_retrieval_limits(components, limits):
    index, chunks = components

    with pytest.raises(ValueError, match="Invalid retrieval limits"):
        RAGPipeline(
            index=index,
            chunks=chunks,
            llm=Mock(),
            reranker=Mock(),
            model_name="test-model",
            **limits,
        )


def test_pipeline_rejects_invalid_context_limit(components):
    index, chunks = components

    with pytest.raises(ValueError, match="Context limit"):
        RAGPipeline(
            index=index,
            chunks=chunks,
            llm=Mock(),
            reranker=Mock(),
            model_name="test-model",
            max_context_chars=0,
        )


def test_pipeline_rejects_empty_model_name(components):
    index, chunks = components

    with pytest.raises(ValueError, match="Model name cannot be empty"):
        RAGPipeline(
            index=index,
            chunks=chunks,
            llm=Mock(),
            reranker=Mock(),
            model_name="   ",
        )


@pytest.mark.parametrize("topic", ["", "   ", "\n\t"])
def test_summarize_rejects_empty_topic(rag, topic):
    with pytest.raises(ValueError, match="Topic cannot be empty"):
        rag.summarize(topic)