"""
Orchestrate retrieval-augmented question answering and summarization.

Coordinates query rewriting, hybrid retrieval, reranking, context
construction, generation, and execution telemetry.
"""

from collections.abc import Iterator
from time import perf_counter

import faiss
from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from sentence_transformers import CrossEncoder

from parrotly.generation.answer import generate_answer, stream_answer
from parrotly.generation.summary import generate_summary
from parrotly.observability.telemetry import RAGMetrics, log_rag_metrics
from parrotly.post_retrieval.context import build_context
from parrotly.post_retrieval.reranking import rerank_documents
from parrotly.pre_retrieval.query_rewriting import rewrite_query
from parrotly.retrieval.hybrid import hybrid_search
from parrotly.retrieval.sparse import build_sparse_retriever


NO_CONTEXT_RESPONSE = "I could not find enough information in the documents."


class RAGPipeline:
    """Coordinate the components of a retrieval-augmented generation system."""

    def __init__(
        self,
        index: faiss.Index,
        chunks: list[Document],
        llm: BaseChatModel,
        reranker: CrossEncoder,
        model_name: str,
        candidate_k: int = 20,
        top_k: int = 5,
        max_context_chars: int = 12000,
    ) -> None:
        if not chunks or index.ntotal != len(chunks):
            raise ValueError("FAISS index and document chunks must match.")

        if candidate_k <= 0 or top_k <= 0 or top_k > candidate_k:
            raise ValueError("Invalid retrieval limits.")

        if max_context_chars <= 0:
            raise ValueError("Context limit must be greater than zero.")

        if not model_name.strip():
            raise ValueError("Model name cannot be empty.")

        self.index = index
        self.chunks = chunks
        self.llm = llm
        self.reranker = reranker
        self.model_name = model_name
        self.candidate_k = candidate_k
        self.top_k = top_k
        self.max_context_chars = max_context_chars

        self.sparse_retriever = build_sparse_retriever(
            chunks,
            top_k=candidate_k,
        )

    def _retrieve_context(self, query: str) -> tuple[str, int]:
        """Retrieve, rerank, and format relevant documents."""
        results = hybrid_search(
            query=query,
            index=self.index,
            sparse_retriever=self.sparse_retriever,
            top_k=self.candidate_k,
            dense_k=self.candidate_k,
        )

        documents = [self.chunks[idx] for idx, _ in results]

        selected = rerank_documents(
            query=query,
            documents=documents,
            reranker=self.reranker,
            top_k=self.top_k,
        )

        context = build_context(
            documents=selected,
            max_chars=self.max_context_chars,
        )

        return context, len(results)

    def _log_metrics(
        self,
        operation: str,
        start_time: float,
        retrieved_documents: int,
    ) -> None:
        """Record execution metrics without logging user content."""
        log_rag_metrics(
            RAGMetrics(
                operation=operation,
                latency_ms=(perf_counter() - start_time) * 1000,
                retrieved_documents=retrieved_documents,
                model=self.model_name,
            )
        )

    def answer(
        self,
        query: str,
        chat_history: list[BaseMessage] | None = None,
    ) -> str:
        """Answer a question using retrieved documents."""
        start_time = perf_counter()

        rewritten_query = rewrite_query(
            query=query,
            llm=self.llm,
            chat_history=chat_history,
        )

        context, retrieved_count = self._retrieve_context(rewritten_query)

        if context:
            response = generate_answer(
                query=query,
                context=context,
                llm=self.llm,
                chat_history=chat_history,
            )
        else:
            response = NO_CONTEXT_RESPONSE

        self._log_metrics("answer", start_time, retrieved_count)
        return response

    def stream(
        self,
        query: str,
        chat_history: list[BaseMessage] | None = None,
    ) -> Iterator[str]:
        """Stream a grounded answer and log metrics after completion."""
        start_time = perf_counter()

        rewritten_query = rewrite_query(
            query=query,
            llm=self.llm,
            chat_history=chat_history,
        )

        context, retrieved_count = self._retrieve_context(rewritten_query)

        if context:
            yield from stream_answer(
                query=query,
                context=context,
                llm=self.llm,
                chat_history=chat_history,
            )
        else:
            yield NO_CONTEXT_RESPONSE

        self._log_metrics("answer_stream", start_time, retrieved_count)

    def summarize(self, topic: str) -> str:
        """Summarize documents relevant to the requested topic."""
        if not topic.strip():
            raise ValueError("Topic cannot be empty.")

        start_time = perf_counter()
        context, retrieved_count = self._retrieve_context(topic)

        if context:
            response = generate_summary(
                topic=topic,
                context=context,
                llm=self.llm,
            )
        else:
            response = NO_CONTEXT_RESPONSE

        self._log_metrics("summary", start_time, retrieved_count)
        return response
