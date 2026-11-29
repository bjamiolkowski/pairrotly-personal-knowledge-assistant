"""Prepare document previews for the sources displayed in the UI."""

from pathlib import PurePosixPath

from langchain_core.documents import Document


def _extract_filename(source: str) -> str:
    """Extract a filename from a Windows or POSIX path."""
    return PurePosixPath(source.replace("\\", "/")).name


def _extract_page(document: Document) -> int | None:
    """Convert zero-based page metadata to a display page number."""
    page = document.metadata.get("page")

    if isinstance(page, int) and not isinstance(page, bool) and page >= 0:
        return page + 1

    return None


def _build_quote(content: str, max_chars: int) -> str:
    """Create a concise preview from the original document text."""
    text = " ".join(content.split())

    if len(text) <= max_chars:
        return text

    limit = max_chars - 1
    excerpt = text[:limit]

    if (
        not excerpt.endswith(" ")
        and text[limit] != " "
        and " " in excerpt
    ):
        excerpt = excerpt.rsplit(" ", 1)[0]

    return excerpt.rstrip() + "…"


def normalize_sources(
    chunks: list[Document],
    max_sources: int = 3,
    quote_chars: int = 210,
) -> list[dict]:
    """Prepare source previews while preserving retrieval order."""
    if max_sources <= 0:
        return []

    if quote_chars < 12:
        raise ValueError("quote_chars must be at least 12.")

    sources: list[dict] = []
    seen: set[str] = set()

    for chunk in chunks:
        source = chunk.metadata.get("source")

        if not source or not chunk.page_content.strip():
            continue

        filename = _extract_filename(str(source))
        key = filename.casefold()

        if not filename or key in seen:
            continue

        sources.append(
            {
                "filename": filename,
                "page": _extract_page(chunk),
                "quote": _build_quote(
                    chunk.page_content,
                    quote_chars,
                ),
            }
        )

        seen.add(key)

        if len(sources) >= max_sources:
            break

    return sources


def compact_saved_sources(
    sources: list[dict],
    max_sources: int = 3,
) -> list[dict]:
    """Deduplicate source previews stored in conversation history."""
    if max_sources <= 0:
        return []

    result: list[dict] = []
    seen: set[str] = set()

    for source in sources:
        filename = str(source.get("filename") or "").strip()
        key = filename.casefold()

        if not filename or key in seen:
            continue

        result.append(
            {
                "filename": filename,
                "page": source.get("page"),
                "quote": str(source.get("quote") or ""),
            }
        )

        seen.add(key)

        if len(result) >= max_sources:
            break

    return result