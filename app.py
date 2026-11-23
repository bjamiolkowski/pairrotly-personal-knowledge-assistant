"""Streamlit interface for the Parrotly personal knowledge assistant.

Provides document ingestion, grounded chat, and topic-based summaries.
"""

import json
import logging
import os
from html import escape
from pathlib import Path
from urllib.request import urlopen

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from parrotly.generation.providers import build_chat_model
from parrotly.indexing.knowledge_base import rebuild_knowledge_base
from parrotly.orchestration.pipeline import RAGPipeline
from parrotly.post_retrieval.reranking import build_reranker
from parrotly.utils.io import load_chunks, load_index
from src.config import DATA_DIR, GEN_MODEL, OLLAMA_BASE_URL


logger = logging.getLogger(__name__)
STYLE_PATH = Path(__file__).resolve().parent / "assets" / "styles.css"
SUPPORTED_EXTENSIONS = {".pdf", ".txt"}
PROVIDER_LABELS = {
    "ollama": "Ollama (Local)",
    "openai": "OpenAI API",
    "anthropic": "Anthropic API",
}
MODEL_OPTIONS = {
    "openai": ["gpt-5.4-mini", "gpt-5.4", "gpt-5.6"],
    "anthropic": ["claude-haiku-5-5", "claude-sonnet-5-5"],
}
PROVIDER_HELP = {
    "ollama": "Runs locally through Ollama.",
    "openai": "Uses OpenAI API. API usage may incur charges.",
    "anthropic": "Uses Anthropic API. API usage may incur charges.",
}
MAX_FILES_PER_UPLOAD = 5
MAX_LIBRARY_FILES = 20


def setup_page() -> None:
    """Configure the page and apply the existing Parrotly stylesheet."""
    st.set_page_config(page_title="Parrotly", page_icon="🦜", layout="wide")

    if STYLE_PATH.is_file():
        st.markdown(
            f"<style>{STYLE_PATH.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True,
        )


def init_session_state() -> None:
    """Initialize the conversation for the current browser session."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "upload_version" not in st.session_state:
        st.session_state.upload_version = 0


@st.cache_data(ttl=30, show_spinner=False)
def installed_ollama_models() -> list[str]:
    """Read installed model names using Ollama's local /api/tags endpoint."""
    try:
        with urlopen(f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags", timeout=3) as response:
            models = json.load(response).get("models", [])
    except (OSError, ValueError):
        return []

    embedding_only = {"nomic-embed-text", "mxbai-embed-large", "all-minilm", "bge-m3"}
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

    if key := os.getenv(key_name):
        return key

    try:
        return st.secrets.get(key_name)
    except FileNotFoundError:
        return None


@st.cache_resource(show_spinner=False)
def load_knowledge_base():
    """Cache the FAISS index and chunks, independently of the selected LLM."""
    try:
        return load_index(), load_chunks()
    except FileNotFoundError:
        return None


@st.cache_resource(show_spinner=False)
def load_reranker():
    """Keep the expensive local cross-encoder loaded between UI reruns."""
    return build_reranker()


def load_pipeline(provider: str, model: str) -> RAGPipeline | None:
    """Create a pipeline using the chosen chat model and existing retrieval data."""
    knowledge_base = load_knowledge_base()
    if knowledge_base is None:
        return None

    index, chunks = knowledge_base
    llm = build_chat_model(provider, model, api_key=configured_api_key(provider))
    return RAGPipeline(
        index=index,
        chunks=chunks,
        llm=llm,
        reranker=load_reranker(),
        model_name=model,
    )


def existing_documents() -> list[Path]:
    """List supported documents currently saved in the local library."""
    if not DATA_DIR.is_dir():
        return []

    return sorted(
        path
        for path in DATA_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def uploaded_filename(uploaded_file) -> str:
    """Return the basename of an uploaded file, including Windows paths."""
    return Path(uploaded_file.name.replace("\\", "/")).name


def validate_document_limits(uploaded_files: list | None) -> str | None:
    """Check per-upload and total-library limits before writing files."""
    selected = uploaded_files or []
    saved = existing_documents()

    if len(selected) > MAX_FILES_PER_UPLOAD:
        return f"You can select up to {MAX_FILES_PER_UPLOAD} files at a time."

    if len(saved) > MAX_LIBRARY_FILES:
        return (
            f"Your library contains more than {MAX_LIBRARY_FILES} documents. "
            "Remove the excess files before rebuilding."
        )

    incoming_names = []
    for uploaded_file in selected:
        filename = uploaded_filename(uploaded_file)
        if not filename or Path(filename).suffix.lower() not in SUPPORTED_EXTENSIONS:
            return "Only PDF and TXT files are supported."
        incoming_names.append(filename.casefold())

    if len(incoming_names) != len(set(incoming_names)):
        return "Your selection contains duplicate filenames."

    saved_names = {path.name.casefold() for path in saved}
    if saved_names.intersection(incoming_names):
        return "One or more selected documents already exist in your library."

    available_slots = MAX_LIBRARY_FILES - len(saved)
    if len(selected) > available_slots:
        return (
            f"Your library can contain up to {MAX_LIBRARY_FILES} documents. "
            f"You have {available_slots} free slots."
        )

    return None


def update_knowledge_base(uploaded_files: list) -> None:
    """Validate uploads, save documents and rebuild the knowledge base."""
    if not uploaded_files and not existing_documents():
        st.warning("Upload a PDF or TXT file first.")
        return

    # Repeat validation at the point of saving, not only in the sidebar.
    limit_error = validate_document_limits(uploaded_files)
    if limit_error:
        st.error(limit_error)
        return

    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        for uploaded_file in uploaded_files:
            filename = uploaded_filename(uploaded_file)
            (DATA_DIR / filename).write_bytes(uploaded_file.getvalue())

        with st.spinner("Preparing your knowledge base..."):
            rebuild_knowledge_base()

    except Exception as exc:
        logger.exception("Failed to update the knowledge base")
        st.exception(exc)
        return

    load_knowledge_base.clear()
    st.session_state.messages = []
    st.session_state.upload_version += 1
    st.success("Your knowledge base is ready.")
    st.rerun()


def render_sidebar() -> tuple[str, str, str | None]:
    """Render navigation and document controls."""
    with st.sidebar:
        st.markdown(
            '<div class="ps-sidebar-title">Assistant settings</div>',
            unsafe_allow_html=True,
        )

        # The menu stays collapsed until the user opens it.  Using
        # buttons (instead of radio inputs) avoids the native circles.
        if "active_mode" not in st.session_state:
            st.session_state.active_mode = st.session_state.get("sidebar_mode", "Chat")

        mode = st.session_state.active_mode
        with st.expander("Mode", expanded=False):
            for option in ("Chat", "Summarize"):
                slug = option.lower()
                status = "active" if mode == option else "inactive"
                if st.button(
                    option,
                    key=f"parrotly_mode_{slug}_{status}",
                    use_container_width=True,
                ):
                    st.session_state.active_mode = option
                    st.rerun()

        with st.expander("LLM provider settings", expanded=True):
            provider = st.selectbox(
                "Provider",
                options=list(PROVIDER_LABELS),
                format_func=lambda value: PROVIDER_LABELS[value],
                key="parrotly_provider",
            )

            models = (
                installed_ollama_models()
                if provider == "ollama"
                else MODEL_OPTIONS[provider]
            )

            if models:
                default_index = (
                    models.index(GEN_MODEL)
                    if provider == "ollama" and GEN_MODEL in models
                    else 0
                )
                model = st.selectbox(
                    "Model",
                    options=models,
                    index=default_index,
                    key=f"parrotly_model_{provider}",
                )
            else:
                st.selectbox("Model", ["No local models found"], disabled=True)
                st.warning("Start Ollama and install a chat model to continue.")
                model = None

        # No divider here: the bordered LLM panel separates the sections.

        documents = existing_documents()
        saved_count = len(documents)

        st.markdown(
            '<div class="ps-documents-header">'
            '<span>Your documents</span>'
            f'<span class="ps-file-count">{saved_count} saved</span>'
            '</div>',
            unsafe_allow_html=True,
        )

        upload_key = f"sidebar_upload_{st.session_state.upload_version}"
        uploaded_files = st.file_uploader(
            "Add documents",
            type=["pdf", "txt"],
            accept_multiple_files=True,
            label_visibility="collapsed",
            disabled=saved_count >= MAX_LIBRARY_FILES,
            key=upload_key,
        )

        limit_error = validate_document_limits(uploaded_files)
        if limit_error:
            st.error(limit_error)

        if documents:
            # A compact native HTML disclosure keeps saved files out of sight
            # until the user chooses to open the list.
            saved_rows = "".join(
                '<div class="ps-saved-row">'
                '<span class="ps-saved-icon" aria-hidden="true">▤</span>'
                f'<span class="ps-saved-name" title="{escape(doc.name, quote=True)}">'
                f'{escape(doc.name)}</span>'
                '</div>'
                for doc in documents
            )

            folder_icon = (
                '<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" '
                'stroke="currentColor" stroke-width="1.8" '
                'stroke-linecap="round" stroke-linejoin="round">'
                '<path d="M3 7a2 2 0 0 1 2-2h5l2 2h7a2 2 0 0 1 2 2v10H3Z"/>'
                '</svg>'
            )
            chevron_icon = (
                '<svg class="ps-saved-chevron" aria-hidden="true" '
                'viewBox="0 0 24 24" fill="none" '
                'stroke="currentColor" stroke-width="1.8" '
                'stroke-linecap="round" stroke-linejoin="round">'
                '<path d="m6 9 6 6 6-6"/>'
                '</svg>'
            )
            st.markdown(
                '<details class="ps-saved-details">'
                '<summary class="ps-saved-summary">'
                '<span class="ps-saved-summary-label">'
                f'{folder_icon} Saved documents</span>'
                '<span class="ps-saved-summary-right">'
                f'<span class="ps-saved-count">{saved_count}</span>'
                f'{chevron_icon}</span>'
                '</summary>'
                f'<div class="ps-saved-scroll">{saved_rows}</div>'
                '</details>',
                unsafe_allow_html=True,
            )

        if st.button(
            "Build knowledge base",
            type="primary",
            disabled=bool(limit_error) or not (uploaded_files or documents),
            use_container_width=True,
            key="parrotly_build",
        ):
            update_knowledge_base(uploaded_files)

        st.markdown('<div class="ps-divider"></div>', unsafe_allow_html=True)

        # Keep this control visible and clickable. It clears only the chat,
        # without deleting documents, the FAISS index or model selection.
        if st.button(
            "Clear conversation",
            use_container_width=True,
            key="parrotly_clear",
        ):
            st.session_state.messages = []
            st.rerun()

    return mode, provider, model


def render_header() -> None:
    """Display the product introduction."""
    st.title("🦜 Parrotly")
    st.markdown(
        "**Personal Knowledge Assistant** powered by Retrieval-Augmented Generation."
    )
    st.markdown(
        "Upload your documents, build your private knowledge base, "
        "and get AI answers grounded in your own content."
    )


def render_chat(pipeline: RAGPipeline) -> None:
    """Display the conversation and stream grounded answers."""
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    query = st.chat_input("Ask a question about your documents")
    if not query:
        return

    history = [
        HumanMessage(content=message["content"])
        if message["role"] == "user"
        else AIMessage(content=message["content"])
        for message in st.session_state.messages
    ]

    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        try:
            answer = st.write_stream(
                pipeline.stream(query=query, chat_history=history)
            )
        except Exception:
            logger.exception("Failed to generate a RAG answer")
            st.session_state.messages.pop()
            st.error("Could not generate an answer. Please try again.")
            return

    st.session_state.messages.append({"role": "assistant", "content": answer})


def render_summary(pipeline: RAGPipeline) -> None:
    """Generate a summary for a user-specified topic."""
    st.subheader("Summarize your documents")

    with st.form("summary_form"):
        topic = st.text_area(
            "Summary focus",
            placeholder="What would you like to summarize?",
            height=100,
        )
        submitted = st.form_submit_button("Generate summary")

    if not submitted:
        return

    if not topic.strip():
        st.warning("Enter a topic or summarization request.")
        return

    try:
        with st.spinner("Reading relevant documents..."):
            summary = pipeline.summarize(topic.strip())
    except Exception:
        logger.exception("Failed to generate a summary")
        st.error("Could not generate the summary. Please try again.")
        return

    st.markdown(summary)


def main() -> None:
    """Run the Parrotly application."""
    setup_page()
    init_session_state()
    mode, provider, model = render_sidebar()
    render_header()

    if model is None:
        st.info("Choose an available model to begin.")
        st.stop()

    if provider in {"openai", "anthropic"} and not configured_api_key(provider):
        key = "OPENAI_API_KEY" if provider == "openai" else "ANTHROPIC_API_KEY"
        st.warning(f"Configure {key} in your environment or Streamlit secrets.")
        st.stop()

    try:
        pipeline = load_pipeline(provider, model)
    except Exception:
        logger.exception("Failed to initialize the RAG pipeline")
        st.error("Could not load the knowledge base. Check the server logs.")
        st.stop()

    if pipeline is None:
        st.info("Upload your documents and click 'Build knowledge base' to begin.")
        st.stop()

    if mode == "Chat":
        render_chat(pipeline)
    else:
        render_summary(pipeline)


if __name__ == "__main__":
    main()
