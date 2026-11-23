"""
Expose the Parrotly RAG pipeline through a FastAPI application.

Loads retrieval resources and models at startup and provides
endpoints for health checks and question answering.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from langchain_core.messages import AIMessage, HumanMessage
from langchain_ollama import ChatOllama

from api.schemas import AskRequest, AskResponse
from parrotly.orchestration.pipeline import RAGPipeline
from parrotly.post_retrieval.reranking import build_reranker
from parrotly.utils.io import load_chunks, load_index
from src.config import GEN_MODEL, OLLAMA_BASE_URL


logger = logging.getLogger(__name__)


def build_pipeline() -> RAGPipeline:
    """Initialize the RAG pipeline from saved knowledge base artifacts."""
    index = load_index()
    chunks = load_chunks()

    llm = ChatOllama(
        model=GEN_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
    )

    reranker = build_reranker()

    return RAGPipeline(
        index=index,
        chunks=chunks,
        llm=llm,
        reranker=reranker,
        model_name=GEN_MODEL,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize application resources once at startup."""
    app.state.pipeline = build_pipeline()

    try:
        yield
    finally:
        app.state.pipeline = None


app = FastAPI(
    title="Parrotly API",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, str]:
    """Return the API health status."""
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest, http_request: Request) -> AskResponse:
    """Answer a question using the RAG pipeline."""
    pipeline = getattr(http_request.app.state, "pipeline", None)

    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="RAG pipeline is not ready.",
        )

    history = [
        HumanMessage(content=message.content)
        if message.role == "user"
        else AIMessage(content=message.content)
        for message in request.history
    ]

    try:
        answer = pipeline.answer(
            query=request.query,
            chat_history=history,
        )
    except Exception as exc:
        logger.exception("RAG request failed.")
        raise HTTPException(
            status_code=500,
            detail="Failed to generate an answer.",
        ) from exc

    return AskResponse(answer=answer)