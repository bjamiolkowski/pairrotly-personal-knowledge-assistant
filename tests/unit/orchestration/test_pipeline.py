"""Unit tests for RAG pipeline orchestration."""

from unittest.mock import Mock

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import HumanMessage

import pairrotly.orchestration.pipeline as pipeline_module
from pairrotly.orchestration.pipeline import NO_CONTEXT_RESPONSE, RAGPipeline


@pytest.fixture
def documents() -> list[Document]:
    """Provide sample documents for pipeline tests."""
    return [
        Document(
            id="chunk-1",
            page_content="The process consists of three stages.",
            metadata={"source": "process.txt"},
        ),
        Document(
            id="chunk-2",
            page_content="The system requires regular maintenance.",
            metadata={"source": "maintenance.txt"},
        ),
        Document(
            id="chunk-3",
            page_content="Data validation improves data quality.",
            metadata={"source": "validation.txt"},
        ),
    ]


@pytest.fixture
def rag() -> RAGPipeline:
    """Initialize a pipeline without loading real models."""
    return RAGPipeline(
        llm=FakeListChatModel(responses=["Sample response."]),
        reranker=Mock(),
        model_name="test-model",
        candidate_k=3,
        top_k=2,
    )


@pytest.fixture
def mock_log(
    monkeypatch: pytest.MonkeyPatch,
) -> Mock:
    """Replace execution telemetry with a mock."""
    mock = Mock()

    monkeypatch.setattr(
        pipeline_module,
        "log_rag_metrics",
        mock,
    )

    return mock


def test_pipeline_uses_default_configuration() -> None:
    pipeline = RAGPipeline(
        llm=Mock(),
        reranker=Mock(),
        model_name="test-model",
    )

    assert pipeline.candidate_k == pipeline_module.HYBRID_TOP_K
    assert pipeline.top_k == pipeline_module.RERANK_TOP_K
    assert pipeline.max_context_chars == pipeline_module.MAX_CONTEXT_CHARS


def test_pipeline_strips_model_name() -> None:
    pipeline = RAGPipeline(
        llm=Mock(),
        reranker=Mock(),
        model_name="  test-model  ",
    )

    assert pipeline.model_name == "test-model"


def test_retrieve_context_reranks_documents(
    rag: RAGPipeline,
    documents: list[Document],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hybrid = Mock(
        return_value=[
            (documents[2], 0.032),
            (documents[0], 0.016),
        ]
    )

    rerank = Mock(return_value=[documents[0]])

    context_builder = Mock(
        return_value=(
            "[1]\nThe process consists of three stages.",
            [documents[0]],
        )
    )

    monkeypatch.setattr(
        pipeline_module, "hybrid_search", hybrid
    )
    monkeypatch.setattr(
        pipeline_module, "rerank_documents", rerank
    )
    monkeypatch.setattr(
        pipeline_module,
        "build_context_with_documents",
        context_builder,
    )

    context, count, included_documents = (
        rag._retrieve_context_with_documents("Sample query")
    )

    assert count == 2
    assert context == "[1]\nThe process consists of three stages."
    assert included_documents == [documents[0]]

    hybrid.assert_called_once_with(
        query="Sample query",
        top_k=rag.candidate_k,
        dense_k=max(
            pipeline_module.DENSE_TOP_K,
            rag.candidate_k,
        ),
        sparse_k=max(
            pipeline_module.SPARSE_TOP_K,
            rag.candidate_k,
        ),
    )

    rerank.assert_called_once_with(
        query="Sample query",
        documents=[documents[2], documents[0]],
        reranker=rag.reranker,
        top_k=rag.top_k,
    )

    context_builder.assert_called_once_with(
        documents=[documents[0]],
        max_chars=rag.max_context_chars,
    )


def test_retrieve_context_handles_empty_results(
    rag: RAGPipeline,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hybrid = Mock(return_value=[])
    rerank = Mock()
    context_builder = Mock()

    monkeypatch.setattr(
        pipeline_module, "hybrid_search", hybrid
    )
    monkeypatch.setattr(
        pipeline_module, "rerank_documents", rerank
    )
    monkeypatch.setattr(
        pipeline_module,
        "build_context_with_documents",
        context_builder,
    )

    result = rag._retrieve_context_with_documents(
        "Sample query"
    )

    assert result == ("", 0, [])

    rerank.assert_not_called()
    context_builder.assert_not_called()


def test_answer_rewrites_query_once(
    rag: RAGPipeline,
    monkeypatch: pytest.MonkeyPatch,
    mock_log: Mock,
) -> None:
    history = [
        HumanMessage(content="What is data validation?")
    ]

    rewrite = Mock(
        return_value="What are the benefits of data validation?"
    )
    retrieve = Mock(
        return_value=("[1]\nData validation improves data quality.", 2)
    )
    generate = Mock(
        return_value="It improves data quality. [1]"
    )

    monkeypatch.setattr(
        pipeline_module, "rewrite_query", rewrite
    )
    monkeypatch.setattr(
        rag, "_retrieve_context", retrieve
    )
    monkeypatch.setattr(
        pipeline_module, "generate_answer", generate
    )

    result = rag.answer(
        "What are its benefits?",
        chat_history=history,
    )

    assert result == "It improves data quality. [1]"

    rewrite.assert_called_once_with(
        query="What are its benefits?",
        llm=rag.llm,
        chat_history=history,
    )

    retrieve.assert_called_once_with(
        "What are the benefits of data validation?"
    )

    generate.assert_called_once_with(
        query="What are the benefits of data validation?",
        context="[1]\nData validation improves data quality.",
        llm=rag.llm,
        chat_history=history,
    )

    mock_log.assert_called_once()

    metrics = mock_log.call_args.args[0]

    assert metrics.operation == "answer"
    assert metrics.retrieved_documents == 2
    assert metrics.model == "test-model"
    assert metrics.latency_ms >= 0
    assert metrics.status == "success"


def test_answer_without_context_skips_generation(
    rag: RAGPipeline,
    monkeypatch: pytest.MonkeyPatch,
    mock_log: Mock,
) -> None:
    monkeypatch.setattr(
        pipeline_module,
        "rewrite_query",
        Mock(return_value="Sample query"),
    )
    monkeypatch.setattr(
        rag,
        "_retrieve_context",
        Mock(return_value=("", 0)),
    )

    generate = Mock()

    monkeypatch.setattr(
        pipeline_module, "generate_answer", generate
    )

    result = rag.answer("Sample question?")

    assert result == NO_CONTEXT_RESPONSE

    generate.assert_not_called()
    mock_log.assert_called_once()

    metrics = mock_log.call_args.args[0]

    assert metrics.operation == "answer"
    assert metrics.retrieved_documents == 0
    assert metrics.status == "success"


def test_stream_generates_chunks_and_logs_after_completion(
    rag: RAGPipeline,
    documents: list[Document],
    monkeypatch: pytest.MonkeyPatch,
    mock_log: Mock,
) -> None:
    rewrite = Mock(return_value="Sample query")

    retrieve = Mock(
        return_value=(
            "Sample context.",
            2,
            [documents[0]],
        )
    )

    generate = Mock(
        return_value=iter(["Hello", " world"])
    )

    monkeypatch.setattr(
        pipeline_module, "rewrite_query", rewrite
    )
    monkeypatch.setattr(
        rag, "_retrieve_context_with_documents", retrieve
    )
    monkeypatch.setattr(
        pipeline_module, "stream_answer", generate
    )

    stream = rag.stream("Sample question?")

    assert next(stream) == "Hello"

    mock_log.assert_not_called()

    assert list(stream) == [" world"]

    rewrite.assert_called_once()
    retrieve.assert_called_once_with("Sample query")

    generate.assert_called_once_with(
        query="Sample query",
        context="Sample context.",
        llm=rag.llm,
        chat_history=None,
    )

    mock_log.assert_called_once()

    metrics = mock_log.call_args.args[0]

    assert metrics.operation == "answer_stream"
    assert metrics.retrieved_documents == 2
    assert metrics.status == "success"


def test_stream_with_sources_retrieves_documents_once(
    rag: RAGPipeline,
    documents: list[Document],
    monkeypatch: pytest.MonkeyPatch,
    mock_log: Mock,
) -> None:
    history = [
        HumanMessage(content="Sample previous question.")
    ]

    rewrite = Mock(return_value="Rewritten question")

    retrieve = Mock(
        return_value=(
            "Sample context.",
            3,
            [documents[0], documents[2]],
        )
    )

    generate = Mock(
        return_value=iter(["Sample ", "answer."])
    )

    monkeypatch.setattr(
        pipeline_module, "rewrite_query", rewrite
    )
    monkeypatch.setattr(
        rag, "_retrieve_context_with_documents", retrieve
    )
    monkeypatch.setattr(
        pipeline_module, "stream_answer", generate
    )

    tokens, sources = rag.stream_with_sources(
        "Sample question?",
        chat_history=history,
    )

    assert sources == [documents[0], documents[2]]

    rewrite.assert_called_once_with(
        query="Sample question?",
        llm=rag.llm,
        chat_history=history,
    )

    retrieve.assert_called_once_with("Rewritten question")

    generate.assert_not_called()
    mock_log.assert_not_called()

    assert "".join(tokens) == "Sample answer."

    generate.assert_called_once_with(
        query="Rewritten question",
        context="Sample context.",
        llm=rag.llm,
        chat_history=history,
    )

    retrieve.assert_called_once()
    mock_log.assert_called_once()

    metrics = mock_log.call_args.args[0]

    assert metrics.operation == "answer_stream"
    assert metrics.retrieved_documents == 3
    assert metrics.status == "success"


def test_stream_with_sources_returns_only_included_documents(
    rag: RAGPipeline,
    monkeypatch: pytest.MonkeyPatch,
    mock_log: Mock,
) -> None:
    oversized_document = Document(
        id="chunk-1",
        page_content="A" * 100,
    )
    short_document = Document(
        id="chunk-2",
        page_content="Short content.",
    )

    rag.max_context_chars = 20

    monkeypatch.setattr(
        pipeline_module,
        "rewrite_query",
        Mock(return_value="Sample query"),
    )

    monkeypatch.setattr(
        pipeline_module,
        "hybrid_search",
        Mock(
            return_value=[
                (oversized_document, 0.032),
                (short_document, 0.016),
            ]
        ),
    )

    monkeypatch.setattr(
        pipeline_module,
        "rerank_documents",
        Mock(
            return_value=[
                oversized_document,
                short_document,
            ]
        ),
    )

    generate = Mock(
        return_value=iter(["Sample answer. [1]"])
    )

    monkeypatch.setattr(
        pipeline_module, "stream_answer", generate
    )

    tokens, sources = rag.stream_with_sources(
        "Sample question?"
    )

    assert sources == [short_document]
    assert "".join(tokens) == "Sample answer. [1]"

    generate.assert_called_once_with(
        query="Sample query",
        context="[1]\nShort content.",
        llm=rag.llm,
        chat_history=None,
    )

    mock_log.assert_called_once()

    metrics = mock_log.call_args.args[0]

    assert metrics.retrieved_documents == 2
    assert metrics.status == "success"


def test_stream_without_context(
    rag: RAGPipeline,
    monkeypatch: pytest.MonkeyPatch,
    mock_log: Mock,
) -> None:
    monkeypatch.setattr(
        pipeline_module,
        "rewrite_query",
        Mock(return_value="Sample query"),
    )

    monkeypatch.setattr(
        rag,
        "_retrieve_context_with_documents",
        Mock(return_value=("", 0, [])),
    )

    generate = Mock()

    monkeypatch.setattr(
        pipeline_module, "stream_answer", generate
    )

    assert list(rag.stream("Sample question?")) == [
        NO_CONTEXT_RESPONSE
    ]

    generate.assert_not_called()
    mock_log.assert_called_once()

    metrics = mock_log.call_args.args[0]

    assert metrics.operation == "answer_stream"
    assert metrics.retrieved_documents == 0
    assert metrics.status == "success"


def test_stream_with_sources_without_context(
    rag: RAGPipeline,
    monkeypatch: pytest.MonkeyPatch,
    mock_log: Mock,
) -> None:
    monkeypatch.setattr(
        pipeline_module,
        "rewrite_query",
        Mock(return_value="Sample query"),
    )

    monkeypatch.setattr(
        rag,
        "_retrieve_context_with_documents",
        Mock(return_value=("", 2, [])),
    )

    generate = Mock()

    monkeypatch.setattr(
        pipeline_module, "stream_answer", generate
    )

    tokens, sources = rag.stream_with_sources(
        "Sample question?"
    )

    assert sources == []
    assert list(tokens) == [NO_CONTEXT_RESPONSE]

    generate.assert_not_called()
    mock_log.assert_called_once()

    metrics = mock_log.call_args.args[0]

    assert metrics.operation == "answer_stream"
    assert metrics.retrieved_documents == 2
    assert metrics.status == "success"


def test_stream_logs_metrics_on_generation_failure(
    rag: RAGPipeline,
    documents: list[Document],
    monkeypatch: pytest.MonkeyPatch,
    mock_log: Mock,
) -> None:
    monkeypatch.setattr(
        pipeline_module,
        "rewrite_query",
        Mock(return_value="Sample query"),
    )

    monkeypatch.setattr(
        rag,
        "_retrieve_context_with_documents",
        Mock(
            return_value=(
                "Sample context.",
                2,
                [documents[0]],
            )
        ),
    )

    monkeypatch.setattr(
        pipeline_module,
        "stream_answer",
        Mock(side_effect=RuntimeError("Generation failed")),
    )

    with pytest.raises(
        RuntimeError,
        match="Generation failed",
    ):
        list(rag.stream("Sample question?"))

    mock_log.assert_called_once()

    metrics = mock_log.call_args.args[0]

    assert metrics.operation == "answer_stream"
    assert metrics.retrieved_documents == 2
    assert metrics.status == "error"


def test_stream_logs_cancelled_status(
    rag: RAGPipeline,
    documents: list[Document],
    monkeypatch: pytest.MonkeyPatch,
    mock_log: Mock,
) -> None:
    monkeypatch.setattr(
        pipeline_module,
        "rewrite_query",
        Mock(return_value="Sample query"),
    )

    monkeypatch.setattr(
        rag,
        "_retrieve_context_with_documents",
        Mock(
            return_value=(
                "Sample context.",
                2,
                [documents[0]],
            )
        ),
    )

    monkeypatch.setattr(
        pipeline_module,
        "stream_answer",
        Mock(return_value=iter(["First", " second", " third"])),
    )

    tokens = rag.stream("Sample question?")

    assert next(tokens) == "First"

    mock_log.assert_not_called()

    tokens.close()

    mock_log.assert_called_once()

    metrics = mock_log.call_args.args[0]

    assert metrics.operation == "answer_stream"
    assert metrics.status == "cancelled"
    assert metrics.retrieved_documents == 2


def test_summarize_uses_topic_without_rewriting(
    rag: RAGPipeline,
    monkeypatch: pytest.MonkeyPatch,
    mock_log: Mock,
) -> None:
    retrieve = Mock(
        return_value=("[1]\nProcessing stages.", 2)
    )
    generate = Mock(
        return_value="Sample summary. [1]"
    )
    rewrite = Mock()

    monkeypatch.setattr(
        rag, "_retrieve_context", retrieve
    )
    monkeypatch.setattr(
        pipeline_module, "generate_summary", generate
    )
    monkeypatch.setattr(
        pipeline_module, "rewrite_query", rewrite
    )

    result = rag.summarize("  Processing stages  ")

    assert result == "Sample summary. [1]"

    retrieve.assert_called_once_with("Processing stages")

    generate.assert_called_once_with(
        topic="Processing stages",
        context="[1]\nProcessing stages.",
        llm=rag.llm,
    )

    rewrite.assert_not_called()
    mock_log.assert_called_once()

    metrics = mock_log.call_args.args[0]

    assert metrics.operation == "summary"
    assert metrics.retrieved_documents == 2
    assert metrics.status == "success"


def test_summarize_without_context(
    rag: RAGPipeline,
    monkeypatch: pytest.MonkeyPatch,
    mock_log: Mock,
) -> None:
    monkeypatch.setattr(
        rag,
        "_retrieve_context",
        Mock(return_value=("", 0)),
    )

    generate = Mock()

    monkeypatch.setattr(
        pipeline_module, "generate_summary", generate
    )

    assert rag.summarize("Missing topic") == NO_CONTEXT_RESPONSE

    generate.assert_not_called()
    mock_log.assert_called_once()

    metrics = mock_log.call_args.args[0]

    assert metrics.operation == "summary"
    assert metrics.retrieved_documents == 0
    assert metrics.status == "success"


@pytest.mark.parametrize(
    ("operation", "expected_operation"),
    [
        ("answer", "answer"),
        ("stream", "answer_stream"),
        ("summarize", "summary"),
    ],
)
def test_pipeline_logs_retrieval_failure(
    operation: str,
    expected_operation: str,
    rag: RAGPipeline,
    monkeypatch: pytest.MonkeyPatch,
    mock_log: Mock,
) -> None:
    monkeypatch.setattr(
        pipeline_module,
        "rewrite_query",
        Mock(return_value="Sample query"),
    )

    monkeypatch.setattr(
        pipeline_module,
        "hybrid_search",
        Mock(side_effect=RuntimeError("Retrieval failed")),
    )

    with pytest.raises(
        RuntimeError,
        match="Retrieval failed",
    ):
        if operation == "stream":
            list(rag.stream("Sample question?"))
        else:
            getattr(rag, operation)("Sample question?")

    mock_log.assert_called_once()

    metrics = mock_log.call_args.args[0]

    assert metrics.operation == expected_operation
    assert metrics.status == "error"
    assert metrics.retrieved_documents == 0
    assert metrics.latency_ms >= 0


@pytest.mark.parametrize(
    ("operation", "generation_function", "expected_operation"),
    [
        ("answer", "generate_answer", "answer"),
        ("summarize", "generate_summary", "summary"),
    ],
)
def test_pipeline_logs_generation_failure(
    operation: str,
    generation_function: str,
    expected_operation: str,
    rag: RAGPipeline,
    monkeypatch: pytest.MonkeyPatch,
    mock_log: Mock,
) -> None:
    monkeypatch.setattr(
        pipeline_module,
        "rewrite_query",
        Mock(return_value="Sample query"),
    )

    monkeypatch.setattr(
        rag,
        "_retrieve_context",
        Mock(return_value=("Sample context.", 2)),
    )

    monkeypatch.setattr(
        pipeline_module,
        generation_function,
        Mock(side_effect=RuntimeError("Generation failed")),
    )

    with pytest.raises(
        RuntimeError,
        match="Generation failed",
    ):
        getattr(rag, operation)("Sample question?")

    mock_log.assert_called_once()

    metrics = mock_log.call_args.args[0]

    assert metrics.operation == expected_operation
    assert metrics.status == "error"
    assert metrics.retrieved_documents == 2


@pytest.mark.parametrize(
    "limits",
    [
        {"candidate_k": 0},
        {"candidate_k": -1},
        {"top_k": 0},
        {"top_k": -1},
        {"candidate_k": 1, "top_k": 2},
    ],
)
def test_pipeline_rejects_invalid_retrieval_limits(
    limits: dict[str, int],
) -> None:
    with pytest.raises(
        ValueError,
        match="Invalid retrieval limits",
    ):
        RAGPipeline(
            llm=Mock(),
            reranker=Mock(),
            model_name="test-model",
            **limits,
        )


@pytest.mark.parametrize("max_context_chars", [0, -1])
def test_pipeline_rejects_invalid_context_limit(
    max_context_chars: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="Context limit must be greater than zero",
    ):
        RAGPipeline(
            llm=Mock(),
            reranker=Mock(),
            model_name="test-model",
            max_context_chars=max_context_chars,
        )


@pytest.mark.parametrize("model_name", ["", "   ", "\n\t"])
def test_pipeline_rejects_empty_model_name(
    model_name: str,
) -> None:
    with pytest.raises(
        ValueError,
        match="Model name cannot be empty",
    ):
        RAGPipeline(
            llm=Mock(),
            reranker=Mock(),
            model_name=model_name,
        )


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_answer_rejects_empty_query(
    rag: RAGPipeline,
    query: str,
    monkeypatch: pytest.MonkeyPatch,
    mock_log: Mock,
) -> None:
    rewrite = Mock()

    monkeypatch.setattr(
        pipeline_module, "rewrite_query", rewrite
    )

    with pytest.raises(
        ValueError,
        match="Query cannot be empty",
    ):
        rag.answer(query)

    rewrite.assert_not_called()
    mock_log.assert_called_once()

    assert mock_log.call_args.args[0].status == "error"


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_stream_rejects_empty_query(
    rag: RAGPipeline,
    query: str,
    monkeypatch: pytest.MonkeyPatch,
    mock_log: Mock,
) -> None:
    rewrite = Mock()

    monkeypatch.setattr(
        pipeline_module, "rewrite_query", rewrite
    )

    with pytest.raises(
        ValueError,
        match="Query cannot be empty",
    ):
        list(rag.stream(query))

    rewrite.assert_not_called()
    mock_log.assert_called_once()

    assert mock_log.call_args.args[0].status == "error"


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_stream_with_sources_rejects_empty_query(
    rag: RAGPipeline,
    query: str,
    monkeypatch: pytest.MonkeyPatch,
    mock_log: Mock,
) -> None:
    rewrite = Mock()

    monkeypatch.setattr(
        pipeline_module, "rewrite_query", rewrite
    )

    with pytest.raises(
        ValueError,
        match="Query cannot be empty",
    ):
        rag.stream_with_sources(query)

    rewrite.assert_not_called()
    mock_log.assert_called_once()

    assert mock_log.call_args.args[0].status == "error"


@pytest.mark.parametrize("topic", ["", "   ", "\n\t"])
def test_summarize_rejects_empty_topic(
    rag: RAGPipeline,
    topic: str,
    mock_log: Mock,
) -> None:
    with pytest.raises(
        ValueError,
        match="Topic cannot be empty",
    ):
        rag.summarize(topic)

    mock_log.assert_called_once()

    assert mock_log.call_args.args[0].status == "error"