"""Integration tests for TXT and PDF document loading."""

from pathlib import Path

import pymupdf
import pytest
from langchain_core.documents import Document

from pairrotly.indexing import loader


def test_load_txt(tmp_path: Path) -> None:
    file_path = tmp_path / "document.txt"
    file_path.write_text("Random text for testing.", encoding="utf-8")

    documents = loader.load_txt(file_path)

    assert len(documents) == 1
    assert isinstance(documents[0], Document)
    assert documents[0].page_content == "Random text for testing."


def test_load_empty_txt(tmp_path: Path) -> None:
    file_path = tmp_path / "empty.txt"
    file_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="TXT file contains no text"):
        loader.load_txt(file_path)


def test_load_pdf(tmp_path: Path) -> None:
    file_path = tmp_path / "document.pdf"

    with pymupdf.open() as pdf_document:
        page = pdf_document.new_page()
        page.insert_text((72, 72), "Random text for testing.")
        pdf_document.save(file_path)

    documents = loader.load_pdf(file_path)

    assert len(documents) == 1
    assert isinstance(documents[0], Document)
    assert documents[0].page_content == "Random text for testing."
    assert documents[0].metadata["source"] == str(file_path)
    assert documents[0].metadata["page"] == 0
    assert documents[0].metadata["extraction_method"] == "text"


def test_load_scanned_pdf(tmp_path: Path) -> None:
    file_path = tmp_path / "scanned.pdf"

    with pymupdf.open() as pdf_document:
        page = pdf_document.new_page()
        page.insert_text(
            (72, 72),
            "Random text for testing.",
            fontsize=24,
        )
        page_image = page.get_pixmap(dpi=300)

    with pymupdf.open() as scanned_document:
        page = scanned_document.new_page()
        page.insert_image(page.rect, pixmap=page_image)
        scanned_document.save(file_path)

    with pymupdf.open(file_path) as pdf_document:
        assert not pdf_document[0].get_text().strip()

    documents = loader.load_pdf(file_path)

    assert len(documents) == 1
    assert isinstance(documents[0], Document)
    assert "Random text for testing" in documents[0].page_content
    assert documents[0].metadata["source"] == str(file_path)
    assert documents[0].metadata["page"] == 0
    assert documents[0].metadata["extraction_method"] == "ocr"