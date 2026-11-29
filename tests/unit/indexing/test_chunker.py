"""Tests for document chunking."""

from langchain_core.documents import Document

from pairrotly.config import DEFAULT_CHUNK_SIZE
from pairrotly.indexing.chunker import chunk_documents


def test_short_document() -> None:
    document = Document(page_content="Short document.")

    chunks = chunk_documents([document])

    assert len(chunks) == 1
    assert chunks[0].page_content == "Short document."


def test_long_document() -> None:
    document = Document(page_content="Sample text. " * 200)

    chunks = chunk_documents([document])

    assert len(chunks) > 1
    assert all(
        len(chunk.page_content) <= DEFAULT_CHUNK_SIZE
        for chunk in chunks
    )


def test_preserves_metadata() -> None:
    document = Document(
        page_content="Sample content. " * 200,
        metadata={"source": "example.pdf", "page": 0},
    )

    chunks = chunk_documents([document])

    assert len(chunks) > 1
    assert all(
        chunk.metadata == document.metadata
        for chunk in chunks
    )


def test_empty_documents() -> None:
    chunks = chunk_documents([])

    assert chunks == []


def test_custom_chunk_size() -> None:
    document = Document(page_content="Sample text. " * 100)

    chunks = chunk_documents(
        [document],
        chunk_size=100,
        chunk_overlap=20,
    )

    assert len(chunks) > 1
    assert all(
        len(chunk.page_content) <= 100
        for chunk in chunks
    )


def test_chunk_overlap() -> None:
    document = Document(
        page_content="abcdefghijklmnopqrstuvwxyz"
    )

    chunks = chunk_documents(
        [document],
        chunk_size=10,
        chunk_overlap=3,
    )

    assert len(chunks) > 1

    for previous, current in zip(chunks, chunks[1:]):
        assert previous.page_content[-3:] == current.page_content[:3]