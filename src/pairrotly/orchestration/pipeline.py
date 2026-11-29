"""Orchestrate retrieval-augmented question answering and summarization."""

from collections.abc import Iterator
from time import perf_counter
from typing import Literal

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from sentence_transformers import CrossEncoder

from pairrotly.config import (
    DENSE_TOP_K,
    HYBRID_TOP_K,
    MAX_CONTEXT_CHARS,
    RERANK_TOP_K,
    SPARSE_TOP_K,
)
from pairrotly.generation.answer import generate_answer, stream_answer
from pairrotly.generation.summary import generate_summary
from pairrotly.observability.telemetry import RAGMetrics, log_rag_metrics
from pairrotly.post_retrieval.context import build_context_with_documents
from pairrotly.post_retrieval.reranking import rerank_documents
from pairrotly.pre_retrieval.query_rewriting import rewrite_query
from pairrotly.retrieval.hybrid import hybrid_search


NO_CONTEXT_RESPONSE = (
    "I could not find enough information in the documents."
)


class RAGPipeline:
    """Coordinate retrieval, reranking, and grounded generation."""

    def __init__(
        self,
        llm: BaseChatModel,
        reranker: CrossEncoder,
        model_name: str,
        candidate_k: int = HYBRID_TOP_K,
        top_k: int = RERANK_TOP_K,
        max_context_chars: int = MAX_CONTEXT_CHARS,
    ) -> None:
        if candidate_k <= 0 or top_k <= 0 or top_k > candidate_k:
            raise ValueError("Invalid retrieval limits.")

        if max_context_chars <= 0:
            raise ValueError("Context limit must be greater than zero.")

        model_name = model_name.strip()

        if not model_name:
            raise ValueError("Model name cannot be empty.")

        self.llm = llm
        self.reranker = reranker
        self.model_name = model_name
        self.candidate_k = candidate_k
        self.top_k = top_k
        self.max_context_chars = max_context_chars

    def _rewrite_question(
        self,
        query: str,
        chat_history: list[BaseMessage] | None = None,
    ) -> str:
        """Validate and rewrite a question for retrieval."""
        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty.")

        return rewrite_query(
            query=query,
            llm=self.llm,
            chat_history=chat_history,
        )

    def _retrieve_context_with_documents(
        self,
        query: str,
    ) -> tuple[str, int, list[Document]]:
        """Retrieve documents and build context with matching sources."""
        results = hybrid_search(
            query=query,
            top_k=self.candidate_k,
            dense_k=max(DENSE_TOP_K, self.candidate_k),
            sparse_k=max(SPARSE_TOP_K, self.candidate_k),
        )

        retrieved_count = len(results)

        if not results:
            return "", retrieved_count, []

        documents = [
            document for document, _ in results
        ]

        selected_documents = rerank_documents(
            query=query,
            documents=documents,
            reranker=self.reranker,
            top_k=self.top_k,
        )

        context, included_documents = build_context_with_documents(
            documents=selected_documents,
            max_chars=self.max_context_chars,
        )

        return context, retrieved_count, included_documents

    def _retrieve_context(
        self,
        query: str,
    ) -> tuple[str, int]:
        """Retrieve context and the number of retrieved candidates."""
        context, retrieved_count, _ = (
            self._retrieve_context_with_documents(query)
        )

        return context, retrieved_count

    def _log_metrics(
        self,
        operation: str,
        start_time: float,
        retrieved_documents: int,
        status: Literal["success", "error", "cancelled"],
    ) -> None:
        """Record execution metrics without logging user content."""
        log_rag_metrics(
            RAGMetrics(
                operation=operation,
                latency_ms=(perf_counter() - start_time) * 1000,
                retrieved_documents=retrieved_documents,
                model=self.model_name,
                status=status,
            )
        )

    def answer(
        self,
        query: str,
        chat_history: list[BaseMessage] | None = None,
    ) -> str:
        """Answer a question using retrieved documents."""
        start_time = perf_counter()
        retrieved_count = 0
        status: Literal["success", "error", "cancelled"] = "error"

        try:
            rewritten_query = self._rewrite_question(
                query=query,
                chat_history=chat_history,
            )

            context, retrieved_count = self._retrieve_context(
                rewritten_query
            )

            if context:
                response = generate_answer(
                    query=rewritten_query,
                    context=context,
                    llm=self.llm,
                    chat_history=chat_history,
                )
            else:
                response = NO_CONTEXT_RESPONSE

            status = "success"

            return response

        except KeyboardInterrupt:
            status = "cancelled"
            raise

        finally:
            self._log_metrics(
                "answer",
                start_time,
                retrieved_count,
                status,
            )

    def stream(
        self,
        query: str,
        chat_history: list[BaseMessage] | None = None,
    ) -> Iterator[str]:
        """Stream a grounded answer."""
        tokens, _ = self.stream_with_sources(
            query=query,
            chat_history=chat_history,
        )

        yield from tokens

    def stream_with_sources(
        self,
        query: str,
        chat_history: list[BaseMessage] | None = None,
    ) -> tuple[Iterator[str], list[Document]]:
        """Return streamed answers and documents included in the context."""
        start_time = perf_counter()
        retrieved_count = 0

        try:
            rewritten_query = self._rewrite_question(
                query=query,
                chat_history=chat_history,
            )

            context, retrieved_count, included_documents = (
                self._retrieve_context_with_documents(rewritten_query)
            )

        except KeyboardInterrupt:
            self._log_metrics(
                "answer_stream",
                start_time,
                retrieved_count,
                "cancelled",
            )
            raise

        except Exception:
            self._log_metrics(
                "answer_stream",
                start_time,
                retrieved_count,
                "error",
            )
            raise

        def answer_tokens() -> Iterator[str]:
            status: Literal[
                "success", "error", "cancelled"
            ] = "error"

            try:
                if context:
                    yield from stream_answer(
                        query=rewritten_query,
                        context=context,
                        llm=self.llm,
                        chat_history=chat_history,
                    )
                else:
                    yield NO_CONTEXT_RESPONSE

                status = "success"

            except (GeneratorExit, KeyboardInterrupt):
                status = "cancelled"
                raise

            finally:
                self._log_metrics(
                    "answer_stream",
                    start_time,
                    retrieved_count,
                    status,
                )

        return answer_tokens(), included_documents

    def summarize(self, topic: str) -> str:
        """Summarize documents relevant to the requested topic."""
        start_time = perf_counter()
        retrieved_count = 0
        status: Literal["success", "error", "cancelled"] = "error"

        try:
            topic = topic.strip()

            if not topic:
                raise ValueError("Topic cannot be empty.")

            context, retrieved_count = self._retrieve_context(topic)

            if context:
                response = generate_summary(
                    topic=topic,
                    context=context,
                    llm=self.llm,
                )
            else:
                response = NO_CONTEXT_RESPONSE

            status = "success"

            return response

        except KeyboardInterrupt:
            status = "cancelled"
            raise

        finally:
            self._log_metrics(
                "summary",
                start_time,
                retrieved_count,
                status,
            )