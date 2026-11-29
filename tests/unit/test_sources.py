"""Unit tests for document source previews and deduplication."""

import pytest
from langchain_core.documents import Document

from pairrotly.sources import compact_saved_sources, normalize_sources


def make_document(
    filename: str,
    content: str,
    page: int | None = None,
) -> Document:
    """Create a document with optional page metadata."""
    metadata = {"source": filename}

    if page is not None:
        metadata["page"] = page

    return Document(
        page_content=content,
        metadata=metadata,
    )


def test_normalize_sources_returns_empty_for_no_documents() -> None:
    assert normalize_sources([]) == []


@pytest.mark.parametrize(
    "metadata",
    [
        {},
        {"source": ""},
        {"source": None},
    ],
)
def test_normalize_sources_skips_missing_source_metadata(
    metadata: dict,
) -> None:
    document = Document(
        page_content="Sample testing documentation.",
        metadata=metadata,
    )

    assert normalize_sources([document]) == []


@pytest.mark.parametrize("content", ["", "   ", "\n\t"])
def test_normalize_sources_skips_empty_content(
    content: str,
) -> None:
    document = make_document(
        filename="testing.txt",
        content=content,
    )

    assert normalize_sources([document]) == []


@pytest.mark.parametrize(
    ("path", "expected_filename"),
    [
        (r"C:\documents\testing.pdf", "testing.pdf"),
        ("/documents/testing.pdf", "testing.pdf"),
        ("testing.pdf", "testing.pdf"),
    ],
)
def test_normalize_sources_extracts_filename(
    path: str,
    expected_filename: str,
) -> None:
    document = make_document(
        filename=path,
        content="Software testing documentation.",
    )

    sources = normalize_sources([document])

    assert sources[0]["filename"] == expected_filename


@pytest.mark.parametrize(
    ("page", "expected_page"),
    [
        (0, 1),
        (4, 5),
        (99, 100),
        (None, None),
        (-1, None),
        ("4", None),
        (4.5, None),
        (True, None),
    ],
)
def test_normalize_sources_converts_page_metadata(
    page: object,
    expected_page: int | None,
) -> None:
    document = Document(
        page_content="Sample technical documentation.",
        metadata={
            "source": "documentation.pdf",
            "page": page,
        },
    )

    sources = normalize_sources([document])

    assert sources[0]["page"] == expected_page


def test_normalize_sources_deduplicates_by_filename() -> None:
    documents = [
        make_document(
            "testing.pdf",
            "Unit tests verify individual components.",
            page=2,
        ),
        make_document(
            "TESTING.pdf",
            "Integration tests verify component interactions.",
            page=5,
        ),
        make_document(
            "validation.pdf",
            "Data validation improves data quality.",
            page=0,
        ),
    ]

    sources = normalize_sources(documents)

    assert sources == [
        {
            "filename": "testing.pdf",
            "page": 3,
            "quote": "Unit tests verify individual components.",
        },
        {
            "filename": "validation.pdf",
            "page": 1,
            "quote": "Data validation improves data quality.",
        },
    ]


def test_normalize_sources_preserves_reranking_order() -> None:
    documents = [
        make_document("third.pdf", "First ranked document."),
        make_document("first.pdf", "Second ranked document."),
        make_document("third.pdf", "Another document chunk."),
        make_document("second.pdf", "Third ranked document."),
    ]

    sources = normalize_sources(
        documents,
        max_sources=2,
    )

    assert [source["filename"] for source in sources] == [
        "third.pdf",
        "first.pdf",
    ]


def test_normalize_sources_respects_default_limit() -> None:
    documents = [
        make_document(
            f"document-{index}.txt",
            f"Sample document number {index}.",
        )
        for index in range(5)
    ]

    sources = normalize_sources(documents)

    assert len(sources) == 3


@pytest.mark.parametrize("max_sources", [0, -1])
def test_normalize_sources_handles_non_positive_limit(
    max_sources: int,
) -> None:
    document = make_document(
        "testing.txt",
        "Sample testing documentation.",
    )

    assert normalize_sources(
        [document],
        max_sources=max_sources,
    ) == []


@pytest.mark.parametrize("quote_chars", [-1, 0, 11])
def test_normalize_sources_rejects_invalid_quote_limit(
    quote_chars: int,
) -> None:
    document = make_document(
        "testing.txt",
        "Sample testing documentation.",
    )

    with pytest.raises(
        ValueError,
        match="quote_chars must be at least 12",
    ):
        normalize_sources(
            [document],
            quote_chars=quote_chars,
        )


def test_normalize_sources_preserves_short_content() -> None:
    document = make_document(
        "notes.txt",
        "Sample notes.",
    )

    sources = normalize_sources([document])

    assert sources[0]["quote"] == "Sample notes."
    assert sources[0]["page"] is None


def test_normalize_sources_normalizes_whitespace() -> None:
    document = make_document(
        "testing.pdf",
        "  Software testing\n\n improves\t code   quality.  ",
        page=0,
    )

    sources = normalize_sources([document])

    assert sources[0]["quote"] == (
        "Software testing improves code quality."
    )


def test_normalize_sources_truncates_at_word_boundary() -> None:
    document = make_document(
        "testing.txt",
        "Unit tests verify individual software components.",
    )

    sources = normalize_sources(
        [document],
        quote_chars=20,
    )

    assert sources[0]["quote"] == "Unit tests verify…"
    assert len(sources[0]["quote"]) <= 20


def test_normalize_sources_truncates_long_single_word() -> None:
    document = make_document(
        "documentation.txt",
        "A" * 100,
    )

    sources = normalize_sources(
        [document],
        quote_chars=20,
    )

    assert sources[0]["quote"] == "A" * 19 + "…"
    assert len(sources[0]["quote"]) == 20


def test_normalize_sources_preserves_content_at_exact_limit() -> None:
    content = "Testing data"

    document = make_document(
        "testing.txt",
        content,
    )

    sources = normalize_sources(
        [document],
        quote_chars=len(content),
    )

    assert sources[0]["quote"] == content


def test_normalize_sources_uses_original_document_content() -> None:
    content = (
        "Unit testing verifies individual components. "
        "Integration testing verifies their interactions. "
        "Both approaches improve software reliability."
    )

    document = make_document(
        "testing.pdf",
        content,
        page=2,
    )

    sources = normalize_sources(
        [document],
        quote_chars=60,
    )

    quote = sources[0]["quote"]

    assert content.startswith(quote.removesuffix("…"))
    assert len(quote) <= 60
    assert sources[0]["page"] == 3


def test_compact_saved_sources_removes_duplicates() -> None:
    sources = [
        {
            "filename": "testing.pdf",
            "page": 1,
            "quote": "Unit testing.",
        },
        {
            "filename": "TESTING.pdf",
            "page": 2,
            "quote": "Integration testing.",
        },
        {
            "filename": "validation.pdf",
            "page": 3,
            "quote": "Data validation.",
        },
    ]

    result = compact_saved_sources(sources)

    assert result == [sources[0], sources[2]]


def test_compact_saved_sources_skips_missing_filenames() -> None:
    sources = [
        {},
        {"filename": ""},
        {"filename": None},
        {
            "filename": "testing.pdf",
            "page": 1,
            "quote": "Software testing.",
        },
    ]

    result = compact_saved_sources(sources)

    assert result == [sources[3]]


def test_compact_saved_sources_handles_missing_optional_fields() -> None:
    sources = [
        {"filename": "documentation.txt"},
    ]

    result = compact_saved_sources(sources)

    assert result == [
        {
            "filename": "documentation.txt",
            "page": None,
            "quote": "",
        }
    ]


def test_compact_saved_sources_normalizes_filename() -> None:
    sources = [
        {
            "filename": "  testing.pdf  ",
            "page": 1,
            "quote": "Sample testing documentation.",
        },
    ]

    result = compact_saved_sources(sources)

    assert result[0]["filename"] == "testing.pdf"


def test_compact_saved_sources_respects_limit() -> None:
    sources = [
        {
            "filename": f"document-{index}.txt",
            "page": None,
            "quote": f"Sample content {index}.",
        }
        for index in range(5)
    ]

    result = compact_saved_sources(
        sources,
        max_sources=2,
    )

    assert result == sources[:2]


def test_compact_saved_sources_handles_empty_input() -> None:
    assert compact_saved_sources([]) == []


@pytest.mark.parametrize("max_sources", [0, -1])
def test_compact_saved_sources_handles_non_positive_limit(
    max_sources: int,
) -> None:
    sources = [
        {
            "filename": "testing.pdf",
            "page": 1,
            "quote": "Sample content.",
        }
    ]

    assert compact_saved_sources(
        sources,
        max_sources=max_sources,
    ) == []