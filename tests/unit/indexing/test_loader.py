"""Unit tests for document loading and file format handling."""

from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest
from langchain_core.documents import Document

from pairrotly.indexing import loader


def test_load_pdf_with_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file_path = tmp_path / "document.pdf"

    mock_page = Mock()
    mock_page.get_text.return_value = "PDF content"

    mock_open = MagicMock()
    mock_open.return_value.__enter__.return_value = [mock_page]

    monkeypatch.setattr(loader.pymupdf, "open", mock_open)

    documents = loader.load_pdf(file_path)

    assert len(documents) == 1
    assert documents[0].page_content == "PDF content"
    assert documents[0].metadata["source"] == str(file_path)
    assert documents[0].metadata["page"] == 0
    assert documents[0].metadata["extraction_method"] == "text"

    mock_open.assert_called_once_with(file_path)
    mock_page.get_textpage_ocr.assert_not_called()


def test_load_pdf_with_ocr_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file_path = tmp_path / "scanned.pdf"

    mock_page = Mock()
    mock_page.get_text.side_effect = ["", "Recognized text"]

    mock_ocr_text_page = Mock()
    mock_page.get_textpage_ocr.return_value = mock_ocr_text_page

    mock_open = MagicMock()
    mock_open.return_value.__enter__.return_value = [mock_page]

    monkeypatch.setattr(loader.pymupdf, "open", mock_open)

    documents = loader.load_pdf(file_path)

    assert len(documents) == 1
    assert documents[0].page_content == "Recognized text"
    assert documents[0].metadata["source"] == str(file_path)
    assert documents[0].metadata["page"] == 0
    assert documents[0].metadata["extraction_method"] == "ocr"

    mock_page.get_textpage_ocr.assert_called_once_with(
        language=loader.OCR_LANGUAGE,
        dpi=loader.OCR_DPI,
        full=True,
    )

    mock_page.get_text.assert_called_with(
        textpage=mock_ocr_text_page,
    )


def test_load_pdf_without_extractable_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file_path = tmp_path / "empty.pdf"

    mock_page = Mock()
    mock_page.get_text.return_value = ""

    mock_open = MagicMock()
    mock_open.return_value.__enter__.return_value = [mock_page]

    monkeypatch.setattr(loader.pymupdf, "open", mock_open)

    with pytest.raises(
        ValueError,
        match="PDF file contains no extractable text",
    ):
        loader.load_pdf(file_path)

    mock_page.get_textpage_ocr.assert_called_once_with(
        language=loader.OCR_LANGUAGE,
        dpi=loader.OCR_DPI,
        full=True,
    )


def test_load_documents(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    txt_path = tmp_path / "a.txt"
    pdf_path = tmp_path / "b.pdf"

    txt_path.touch()
    pdf_path.touch()

    mock_load_txt = Mock(
        return_value=[Document(page_content="TXT content")]
    )
    mock_load_pdf = Mock(
        return_value=[Document(page_content="PDF content")]
    )

    monkeypatch.setattr(loader, "load_txt", mock_load_txt)
    monkeypatch.setattr(loader, "load_pdf", mock_load_pdf)

    documents = loader.load_documents(tmp_path)

    assert [doc.page_content for doc in documents] == [
        "TXT content",
        "PDF content",
    ]

    mock_load_txt.assert_called_once_with(txt_path)
    mock_load_pdf.assert_called_once_with(pdf_path)


def test_no_supported_documents(tmp_path: Path) -> None:
    (tmp_path / "document.csv").touch()

    with pytest.raises(
        ValueError,
        match="No documents found in directory",
    ):
        loader.load_documents(tmp_path)


def test_ignores_unsupported_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / ".gitkeep").touch()
    (tmp_path / "document.csv").touch()

    txt_path = tmp_path / "document.txt"
    txt_path.touch()

    mock_load_txt = Mock(
        return_value=[Document(page_content="Some data")]
    )

    monkeypatch.setattr(loader, "load_txt", mock_load_txt)

    documents = loader.load_documents(tmp_path)

    assert len(documents) == 1
    assert documents[0].page_content == "Some data"

    mock_load_txt.assert_called_once_with(txt_path)


def test_loader_error_propagation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    txt_path = tmp_path / "document.txt"
    txt_path.touch()

    mock_load_txt = Mock(
        side_effect=OSError("Cannot read document")
    )

    monkeypatch.setattr(loader, "load_txt", mock_load_txt)

    with pytest.raises(OSError, match="Cannot read document"):
        loader.load_documents(tmp_path)

    mock_load_txt.assert_called_once_with(txt_path)