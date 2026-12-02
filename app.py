"""Run the Pairrotly Streamlit application."""

import logging
from pathlib import Path

import streamlit as st

from pairrotly.ui.conversation import render_chat, render_summary
from pairrotly.ui.settings import configured_api_key, load_pipeline
from pairrotly.ui.sidebar import render_sidebar


logger = logging.getLogger(__name__)
STYLE_PATH = Path(__file__).resolve().parent / "assets" / "styles.css"


def setup_page() -> None:
    """Configure the page and apply the existing Pairrotly stylesheet."""
    st.set_page_config(
        page_title="Pairrotly",
        layout="wide",
    )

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
    if "pending_deletions" not in st.session_state:
        st.session_state.pending_deletions = []


def render_header() -> None:
    """Display the product introduction."""
    st.markdown(
        '<h1>P<span style="color: #60A5FA;">ai</span>rrotly</h1>',
        unsafe_allow_html=True,
    )
    st.markdown(
        "**Personal Knowledge Assistant** powered by "
        "Retrieval-Augmented Generation."
    )
    st.markdown(
        "Upload your documents, build your knowledge base, "
        "and get AI answers grounded in your own content."
    )


def main() -> None:
    """Run the Pairrotly application."""
    setup_page()
    init_session_state()

    mode, provider, model = render_sidebar()
    render_header()

    if model is None:
        st.info("Choose an available model to begin.")
        st.stop()

    if provider in {"openai", "anthropic"} and not configured_api_key(provider):
        key = (
            "OPENAI_API_KEY"
            if provider == "openai"
            else "ANTHROPIC_API_KEY"
        )
        st.warning(
            f"Configure {key} in your environment or Streamlit secrets."
        )
        st.stop()

    try:
        pipeline = load_pipeline(provider, model)
    except Exception:
        logger.exception("Failed to initialize the RAG pipeline")
        st.error("Could not load the knowledge base. Check the server logs.")
        st.stop()

    if pipeline is None:
        st.info(
            "Upload your documents and click "
            "'Build knowledge base' to begin."
        )
        st.stop()

    if mode == "Chat":
        render_chat(pipeline)
    else:
        render_summary(pipeline)


if __name__ == "__main__":
    main()