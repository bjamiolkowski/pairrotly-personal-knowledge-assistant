"""Render grounded conversations, source previews, and summaries."""

import logging
from html import escape

import streamlit as st
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from pairrotly.orchestration.pipeline import NO_CONTEXT_RESPONSE, RAGPipeline
from pairrotly.sources import compact_saved_sources, normalize_sources


logger = logging.getLogger(__name__)


def build_numbered_sources(
    documents: list[Document],
) -> list[dict]:
    """Prepare source previews with their original context numbers."""
    sources: list[dict] = []

    for number, document in enumerate(documents, start=1):
        previews = normalize_sources([document])

        for preview in previews:
            sources.append(
                {
                    **preview,
                    "number": number,
                }
            )

    return sources


def render_sources(sources: list[dict]) -> None:
    """Display document previews with their context references."""
    if not sources:
        return

    if all("number" not in source for source in sources):
        sources = compact_saved_sources(sources)

    if not sources:
        return

    label = (
        "1 context source"
        if len(sources) == 1
        else f"{len(sources)} context sources"
    )

    with st.expander(label, expanded=False):
        for source in sources:
            filename = escape(str(source.get("filename", "Document")))
            page = source.get("page")
            number = source.get("number")

            reference = (
                f"[{number}] "
                if isinstance(number, int)
                and not isinstance(number, bool)
                and number > 0
                else ""
            )

            page_html = (
                f'<span class="ps-source-page">p. {page}</span>'
                if isinstance(page, int)
                and not isinstance(page, bool)
                and page > 0
                else ""
            )

            quote = escape(str(source.get("quote", "")))

            st.markdown(
                '<div class="ps-source-entry">'
                f'<div class="ps-source-header">'
                f'<span>{reference}{filename}</span>{page_html}</div>'
                f'<div class="ps-source-quote">“{quote}”</div>'
                '</div>',
                unsafe_allow_html=True,
            )


def render_chat(pipeline: RAGPipeline) -> None:
    """Display the conversation and stream grounded answers."""
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

            if message["role"] == "assistant":
                render_sources(message.get("sources", []))

    query = st.chat_input("Ask a question about your documents")

    if not query:
        return

    history = [
        HumanMessage(content=message["content"])
        if message["role"] == "user"
        else AIMessage(content=message["content"])
        for message in st.session_state.messages
    ]

    st.session_state.messages.append(
        {"role": "user", "content": query}
    )

    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        try:
            tokens, included_documents = pipeline.stream_with_sources(
                query=query,
                chat_history=history,
            )

            answer = st.write_stream(tokens)

            sources = (
                []
                if answer == NO_CONTEXT_RESPONSE
                else build_numbered_sources(included_documents)
            )

            render_sources(sources)

        except Exception:
            logger.exception("Failed to generate a RAG answer")
            st.session_state.messages.pop()
            st.error("Could not generate an answer. Please try again.")
            return

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
        }
    )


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

    topic = topic.strip()

    if not topic:
        st.warning("Enter a topic or summarization request.")
        return

    try:
        with st.spinner("Reading relevant documents..."):
            summary = pipeline.summarize(topic)

    except Exception:
        logger.exception("Failed to generate a summary")
        st.error("Could not generate the summary. Please try again.")
        return

    st.markdown(summary)