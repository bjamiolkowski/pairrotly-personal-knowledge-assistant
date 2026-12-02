"""Shared configuration for the Pairrotly RAG application."""

import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parents[2]

load_dotenv(BASE_DIR / ".env")


# Document library
DATA_DIR = BASE_DIR / "data"

MAX_FILES_PER_UPLOAD = 5
MAX_LIBRARY_FILES = 20


# Ollama
OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434",
)


# Qdrant
QDRANT_URL = os.getenv(
    "QDRANT_URL",
    "http://localhost:6333",
)

QDRANT_COLLECTION_NAME = os.getenv(
    "QDRANT_COLLECTION_NAME",
    "pairrotly",
)


# OCR
OCR_LANGUAGE = "eng"
OCR_DPI = 300


# Chunking
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200


# Dense embeddings
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "nomic-embed-text",
)

EMBEDDING_BATCH_SIZE = 8


# Sparse embeddings
SPARSE_EMBEDDING_MODEL = "Qdrant/bm25"


# Query rewriting
QUERY_REWRITE_MAX_CHARS = 4000
QUERY_REWRITE_HISTORY_MESSAGES = 6
QUERY_REWRITE_HISTORY_MESSAGE_CHARS = 400


# Hybrid retrieval
DENSE_TOP_K = 20
SPARSE_TOP_K = 20
HYBRID_TOP_K = 15
RRF_K = 60


# Reranking
DEFAULT_RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
RERANK_TOP_K = 5


# Context construction
MAX_CONTEXT_CHARS = 12000
MAX_CONTEXT_HISTORY_MESSAGES = 4


# Generation
GENERATION_MODEL = os.getenv(
    "GENERATION_MODEL",
    "llama3.1:8b",
)

OLLAMA_CHAT_TEMPERATURE = 0.0
ANTHROPIC_MAX_TOKENS = 2048
MAX_GENERATION_TOKENS = 2048