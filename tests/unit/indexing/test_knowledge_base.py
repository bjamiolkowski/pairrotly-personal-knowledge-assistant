"""Unit tests for knowledge base rebuilding."""

from unittest.mock import Mock, call

import numpy as np
import pytest
from langchain_core.documents import Document

from pairrotly.indexing import knowledge_base


def test_rebuild_knowledge_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    documents = [
        Document(page_content="Sample document for testing.")
    ]
    chunks = [
        Document(page_content="First sample chunk."),
        Document(page_content="Second sample chunk."),
    ]
    embeddings = np.array(
        [[1.0, 0.0], [0.0, 1.0]],
        dtype=np.float32,
    )

    pipeline = Mock()

    pipeline.load_documents.return_value = documents
    pipeline.chunk_documents.return_value = chunks
    pipeline.embed_documents.return_value = embeddings
    pipeline.replace_collection.return_value = None

    monkeypatch.setattr(
        knowledge_base, "load_documents", pipeline.load_documents
    )
    monkeypatch.setattr(
        knowledge_base, "chunk_documents", pipeline.chunk_documents
    )
    monkeypatch.setattr(
        knowledge_base, "embed_documents", pipeline.embed_documents
    )
    monkeypatch.setattr(
        knowledge_base, "replace_collection", pipeline.replace_collection
    )

    knowledge_base.rebuild_knowledge_base()

    assert pipeline.mock_calls == [
        call.load_documents(knowledge_base.DATA_DIR),
        call.chunk_documents(documents),
        call.embed_documents(chunks),
        call.replace_collection(chunks, embeddings),
    ]


def test_rebuild_knowledge_base_propagates_loader_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_load_documents = Mock(
        side_effect=ValueError("No documents found")
    )
    mock_chunk_documents = Mock()
    mock_embed_documents = Mock()
    mock_replace_collection = Mock()

    monkeypatch.setattr(
        knowledge_base, "load_documents", mock_load_documents
    )
    monkeypatch.setattr(
        knowledge_base, "chunk_documents", mock_chunk_documents
    )
    monkeypatch.setattr(
        knowledge_base, "embed_documents", mock_embed_documents
    )
    monkeypatch.setattr(
        knowledge_base, "replace_collection", mock_replace_collection
    )

    with pytest.raises(ValueError, match="No documents found"):
        knowledge_base.rebuild_knowledge_base()

    mock_chunk_documents.assert_not_called()
    mock_embed_documents.assert_not_called()
    mock_replace_collection.assert_not_called()


def test_rebuild_knowledge_base_rejects_empty_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    documents = [
        Document(page_content="Sample document for testing.")
    ]

    mock_embed_documents = Mock()
    mock_replace_collection = Mock()

    monkeypatch.setattr(
        knowledge_base, "load_documents", lambda _: documents
    )
    monkeypatch.setattr(
        knowledge_base, "chunk_documents", lambda _: []
    )
    monkeypatch.setattr(
        knowledge_base, "embed_documents", mock_embed_documents
    )
    monkeypatch.setattr(
        knowledge_base, "replace_collection", mock_replace_collection
    )

    with pytest.raises(ValueError, match="No chunks were created"):
        knowledge_base.rebuild_knowledge_base()

    mock_embed_documents.assert_not_called()
    mock_replace_collection.assert_not_called()


def test_rebuild_knowledge_base_propagates_embedding_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    documents = [
        Document(page_content="Sample document for testing.")
    ]

    mock_embed_documents = Mock(
        side_effect=RuntimeError("Embedding generation failed")
    )
    mock_replace_collection = Mock()

    monkeypatch.setattr(
        knowledge_base, "load_documents", lambda _: documents
    )
    monkeypatch.setattr(
        knowledge_base, "chunk_documents", lambda _: documents
    )
    monkeypatch.setattr(
        knowledge_base, "embed_documents", mock_embed_documents
    )
    monkeypatch.setattr(
        knowledge_base, "replace_collection", mock_replace_collection
    )

    with pytest.raises(RuntimeError, match="Embedding generation failed"):
        knowledge_base.rebuild_knowledge_base()

    mock_replace_collection.assert_not_called()


def test_rebuild_knowledge_base_propagates_storage_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    documents = [
        Document(page_content="Sample document for testing.")
    ]
    embeddings = np.array([[1.0, 0.0]], dtype=np.float32)

    mock_replace_collection = Mock(
        side_effect=RuntimeError("Collection replacement failed")
    )

    monkeypatch.setattr(
        knowledge_base, "load_documents", lambda _: documents
    )
    monkeypatch.setattr(
        knowledge_base, "chunk_documents", lambda _: documents
    )
    monkeypatch.setattr(
        knowledge_base, "embed_documents", lambda _: embeddings
    )
    monkeypatch.setattr(
        knowledge_base, "replace_collection", mock_replace_collection
    )

    with pytest.raises(RuntimeError, match="Collection replacement failed"):
        knowledge_base.rebuild_knowledge_base()

    mock_replace_collection.assert_called_once_with(
        documents, embeddings
    )