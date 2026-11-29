"""Build source-aware context for grounded language model generation."""

from langchain_core.documents import Document

from pairrotly.config import MAX_CONTEXT_CHARS


def build_context_with_documents(
    documents: list[Document],
    max_chars: int = MAX_CONTEXT_CHARS,
) -> tuple[str, list[Document]]:
    """Build context and return the documents included in it."""
    if max_chars <= 0:
        raise ValueError("max_chars must be greater than zero.")

    blocks: list[str] = []
    included_documents: list[Document] = []
    total_chars = 0

    for document in documents:
        content = document.page_content.strip()

        if not content:
            raise ValueError("Documents must contain non-empty text.")

        metadata = document.metadata
        header = [f"[{len(blocks) + 1}]"]

        if source := metadata.get("source"):
            header.append(f"Source: {source}")

        if metadata.get("page_label") is not None:
            header.append(f"Page: {metadata['page_label']}")
        elif isinstance(metadata.get("page"), int):
            header.append(f"Page: {metadata['page'] + 1}")

        block = f"{' | '.join(header)}\n{content}"

        required_chars = len(block) + (2 if blocks else 0)

        if total_chars + required_chars > max_chars:
            continue

        blocks.append(block)
        included_documents.append(document)
        total_chars += required_chars

    return "\n\n".join(blocks), included_documents


def build_context(
    documents: list[Document],
    max_chars: int = MAX_CONTEXT_CHARS,
) -> str:
    """Build a source-aware context within a character limit."""
    context, _ = build_context_with_documents(
        documents,
        max_chars=max_chars,
    )

    return context