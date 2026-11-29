"""Configure chat providers and initialize the RAG pipeline."""

import json
import os
from urllib.request import urlopen

import streamlit as st
from sentence_transformers import CrossEncoder

from pairrotly.config import EMBEDDING_MODEL, OLLAMA_BASE_URL
from pairrotly.generation.providers import build_chat_model
from pairrotly.library import existing_documents
from pairrotly.orchestration.pipeline import RAGPipeline
from pairrotly.post_retrieval.reranking import build_reranker
from pairrotly.vector_store.collection_state import get_active_collection


PROVIDER_LABELS = {
    "ollama": "Ollama (Local)",
    "openai": "OpenAI API",
    "anthropic": "Anthropic API",
}

MODEL_OPTIONS = {
    "openai": ["gpt-5.4-mini", "gpt-5.4", "gpt-5.6"],
    "anthropic": ["claude-haiku-5-5", "claude-sonnet-5-5"],
}


@st.cache_data(ttl=30, show_spinner=False)
def installed_ollama_models() -> list[str]:
    """Read installed model names using Ollama's local /api/tags endpoint."""
    try:
        with urlopen(f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags", timeout=3) as response:
            payload = json.load(response)
            models = payload.get("models", []) if isinstance(payload, dict) else []
    except (OSError, ValueError):
        return []

    if not isinstance(models, list):
        return []

    embedding_only = {
        "nomic-embed-text",
        "mxbai-embed-large",
        "all-minilm",
        "bge-m3",
        EMBEDDING_MODEL.split(":")[0],
    }
    names = {
        item["name"]
        for item in models
        if isinstance(item, dict)
        and isinstance(item.get("name"), str)
        and item["name"].split(":")[0] not in embedding_only
    }
    return sorted(names)


def configured_api_key(provider: str) -> str | None:
    """Get a server-side API key; never request or display it in the UI."""
    key_name = {
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
    }.get(provider)
    if key_name is None:
        return None

    if key := os.getenv(key_name, "").strip():
        return key

    try:
        key = st.secrets.get(key_name)
        return key.strip() if isinstance(key, str) and key.strip() else None
    except FileNotFoundError:
        return None


@st.cache_resource(show_spinner=False)
def load_reranker() -> CrossEncoder:
    """Keep the expensive local cross-encoder loaded between UI reruns."""
    return build_reranker()


def load_pipeline(provider: str, model: str) -> RAGPipeline | None:
    """Create a pipeline when the document library has an active index."""
    if not existing_documents() or get_active_collection() is None:
        return None

    llm = build_chat_model(
        provider=provider,
        model=model,
        api_key=configured_api_key(provider),
    )

    return RAGPipeline(
        llm=llm,
        reranker=load_reranker(),
        model_name=model,
    )
