"""Load TXT and PDF documents for indexing, including scanned PDFs."""

from pathlib import Path

import pymupdf
from langchain_core.documents import Document

from pairrotly.config import OCR_DPI, OCR_LANGUAGE


def load_txt(file_path: Path) -> list[Document]:
    """Load a UTF-8 text file as a document."""
    text = file_path.read_text(encoding="utf-8")

    if not text.strip():
        raise ValueError(f"TXT file contains no text: {file_path}")

    document = [
        Document(
            page_content=text,
            metadata={"source": str(file_path)},
        )
    ] 

    return document


def load_pdf(file_path: Path) -> list[Document]:
    """Load PDF pages with OCR fallback for scanned pages."""
    documents: list[Document] = []

    with pymupdf.open(file_path) as pdf_document:
        for page_index, page in enumerate(pdf_document):
            text = page.get_text().strip()
            extraction_method = "text"

            if not text:
                ocr_text_page = page.get_textpage_ocr(
                    language=OCR_LANGUAGE,
                    dpi=OCR_DPI,
                    full=True,
                )
                text = page.get_text(textpage=ocr_text_page).strip()
                extraction_method = "ocr"

            if not text:
                continue

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": str(file_path),
                        "page": page_index,
                        "extraction_method": extraction_method,
                    },
                )
            )

    if not documents:
        raise ValueError(f"PDF file contains no extractable text: {file_path}")

    return documents


def load_documents(data_dir: Path) -> list[Document]:
    """Load supported TXT and PDF files from a directory."""
    loaded_documents: list[Document] = []

    for file_path in sorted(data_dir.iterdir()):
        if not file_path.is_file():
            continue

        suffix = file_path.suffix.lower()

        if suffix == ".txt":
            documents = load_txt(file_path)
        elif suffix == ".pdf":
            documents = load_pdf(file_path)
        else:
            continue

        loaded_documents.extend(documents)

    if not loaded_documents:
        raise ValueError(f"No documents found in directory: {data_dir}")

    return loaded_documents