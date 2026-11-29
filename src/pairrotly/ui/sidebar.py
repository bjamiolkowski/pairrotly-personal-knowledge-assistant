"""Render application settings and document library controls."""

import logging
from hashlib import sha256
from html import escape
from pathlib import Path

import streamlit as st

from pairrotly.config import GENERATION_MODEL, MAX_LIBRARY_FILES
from pairrotly.library import (
    apply_document_changes,
    existing_documents,
    validate_document_limits,
)
from pairrotly.ui.settings import (
    MODEL_OPTIONS,
    PROVIDER_LABELS,
    installed_ollama_models,
)


logger = logging.getLogger(__name__)


def uploaded_filename(uploaded_file) -> str:
    """Return the basename of an uploaded file, including Windows paths."""
    return Path(uploaded_file.name.replace("\\", "/")).name


def mark_document_for_removal(filename: str) -> None:
    """Queue a saved document for removal when the user applies changes."""
    pending = st.session_state.pending_deletions
    if filename not in pending:
        pending.append(filename)


def undo_document_removal(filename: str) -> None:
    """Keep a document that was previously queued for removal."""
    pending = st.session_state.pending_deletions
    if filename in pending:
        pending.remove(filename)


def update_knowledge_base(uploaded_files: list) -> None:
    """Save uploads and remove queued documents in one indexed update."""
    pending_deletions = list(st.session_state.pending_deletions)
    if not uploaded_files and not existing_documents():
        st.warning("Upload a PDF or TXT file first.")
        return

    limit_error = validate_document_limits(
        [uploaded_filename(file) for file in uploaded_files],
        pending_deletions,
    )
    if limit_error:
        st.error(limit_error)
        return

    try:
        with st.spinner("Updating your knowledge base..."):
            uploads = [
                (uploaded_filename(file), file.getvalue())
                for file in uploaded_files
            ]
            has_documents = apply_document_changes(uploads, pending_deletions)
    except Exception:
        logger.exception("Failed to update the knowledge base")
        st.error("Could not update the knowledge base. Your previous files were restored if possible.")
        return

    st.session_state.messages = []
    st.session_state.pending_deletions = []
    st.session_state.upload_version += 1
    st.toast("Knowledge base updated." if has_documents else "Knowledge base cleared.")
    st.rerun()


def render_sidebar() -> tuple[str, str, str | None]:
    """Render navigation and document controls."""
    with st.sidebar:
        st.markdown(
            '<div class="ps-sidebar-title">Assistant settings</div>',
            unsafe_allow_html=True,
        )

        # Stable widget keys prevent transient duplicates during reruns.
        if "active_mode" not in st.session_state:
            st.session_state.active_mode = st.session_state.get("sidebar_mode", "Chat")

        def set_active_mode(selected_mode: str) -> None:
            st.session_state.active_mode = selected_mode

        mode = st.session_state.active_mode
        with st.expander("Mode", expanded=False):
            for option in ("Chat", "Summarize"):
                st.button(
                    option,
                    key=f"parrotly_mode_{option.lower()}_button",
                    on_click=set_active_mode,
                    args=(option,),
                    use_container_width=True,
                )

        # Highlight the selected mode without changing its widget key.
        active_slug = mode.lower()
        st.markdown(
            f"""<style>
            [data-testid="stSidebar"]
            .st-key-parrotly_mode_{active_slug}_button button {{
                background: #222d40 !important;
                color: #ffffff !important;
                font-weight: 650 !important;
            }}
            [data-testid="stSidebar"]
            .st-key-parrotly_mode_{active_slug}_button button::before {{
                background-color: #ff7885 !important;
            }}
            [data-testid="stSidebar"]
            .st-key-parrotly_mode_{active_slug}_button button::after {{
                content: "";
                height: 6px;
                width: 6px;
                margin-left: auto;
                border-radius: 50%;
                background: #ff7885;
            }}
            </style>""",
            unsafe_allow_html=True,
        )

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
                    models.index(GENERATION_MODEL)
                    if provider == "ollama" and GENERATION_MODEL in models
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

            if provider != "ollama":
                st.caption(
                    "Questions, conversation context, and retrieved text may be "
                    "sent to the selected API. Usage may incur charges."
                )

        # No divider here: the bordered LLM panel separates the sections.

        documents = existing_documents()
        saved_count = len(documents)
        saved_names = {doc.name for doc in documents}
        pending = st.session_state.pending_deletions
        # Documents may have been changed outside the app.
        st.session_state.pending_deletions = [
            name for name in pending if name in saved_names
        ]
        pending = st.session_state.pending_deletions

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
            disabled=(saved_count - len(pending)) >= MAX_LIBRARY_FILES,
            key=upload_key,
        )

        limit_error = validate_document_limits(
            [uploaded_filename(file) for file in uploaded_files or []],
            pending,
        )
        if limit_error:
            st.error(limit_error)

        if documents:
            # HTML-only lists cannot contain working Streamlit buttons.
            # A native expander supports accessible remove/undo actions.
            with st.container(key="parrotly_saved_panel"):
                with st.expander(f"Saved documents · {saved_count}", expanded=False):
                    with st.container(height=200 if len(documents) > 6 else "content", border=False):
                        for document in documents:
                            filename = document.name
                            marked = filename in pending
                            col_file, col_action = st.columns([4, 1], gap="small")
                            with col_file:
                                label = escape(filename, quote=True)
                                if marked:
                                    st.markdown(
                                        f'<div class="ps-saved-pending" title="{label}">'
                                        f'▤ &nbsp;{label}</div>',
                                        unsafe_allow_html=True,
                                    )
                                else:
                                    st.markdown(
                                        f'<div class="ps-saved-item" title="{label}">'
                                        f'▤ &nbsp;{label}</div>',
                                        unsafe_allow_html=True,
                                    )
                            with col_action:
                                suffix = sha256(filename.encode("utf-8")).hexdigest()[:14]
                                st.button(
                                    "Undo" if marked else "×",
                                    help=(f"Undo removal of {filename}" if marked
                                          else f"Remove {filename}"),
                                    key=f"parrotly_undo_{suffix}" if marked
                                        else f"parrotly_remove_{suffix}",
                                    on_click=(undo_document_removal if marked
                                              else mark_document_for_removal),
                                    args=(filename,),
                                )
                    if pending:
                        st.caption(
                            f"{len(pending)} marked for removal. "
                            "Changes apply when you update the knowledge base."
                        )

        button_label = "Update knowledge base" if pending else "Build knowledge base"
        if st.button(
            button_label,
            type="primary",
            disabled=bool(limit_error) or not (uploaded_files or documents),
            use_container_width=True,
            key="parrotly_build",
        ):
            update_knowledge_base(uploaded_files or [])

        st.markdown('<div class="ps-divider"></div>', unsafe_allow_html=True)

        # Keep this control visible and clickable. It clears only the chat,
        # without deleting documents, the vector index or model selection.
        if st.button(
            "Clear conversation",
            use_container_width=True,
            key="parrotly_clear",
        ):
            st.session_state.messages = []
            st.rerun()

    return mode, provider, model
