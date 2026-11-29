"""Integration tests for knowledge base rebuilding and persistence."""

from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
from langchain_core.documents import Document
from qdrant_client import models

from pairrotly.indexing import knowledge_base
from pairrotly.vector_store import qdrant_store


def test_rebuild_knowledge_base(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    file_path = data_dir / "document.txt"
    file_path.write_text(
        "Sample document content for knowledge base testing.",
        encoding="utf-8",
    )

    alias_name = f"test_pairrotly_{uuid4().hex}"

    monkeypatch.setattr(knowledge_base, "DATA_DIR", data_dir)
    monkeypatch.setattr(
        qdrant_store,
        "QDRANT_COLLECTION_NAME",
        alias_name,
    )

    def mock_embeddings(chunks: list[Document]) -> np.ndarray:
        return np.tile(
            np.array([[1.0, 0.0]], dtype=np.float32),
            (len(chunks), 1),
        )

    monkeypatch.setattr(
        knowledge_base,
        "embed_documents",
        mock_embeddings,
    )

    client = qdrant_store.create_qdrant_client()

    try:
        knowledge_base.rebuild_knowledge_base()

        stored_count = client.count(
            collection_name=alias_name,
            exact=True,
        ).count

        assert stored_count == 1

        points, _ = client.scroll(
            collection_name=alias_name,
            limit=10,
            with_payload=True,
            with_vectors=True,
        )

        assert len(points) == 1

        point = points[0]

        assert point.payload["page_content"] == (
            "Sample document content for knowledge base testing."
        )

        assert point.payload["metadata"]["source"] == str(file_path)

        dense_vector = point.vector[
            qdrant_store.DENSE_VECTOR_NAME
        ]
        sparse_vector = point.vector[
            qdrant_store.SPARSE_VECTOR_NAME
        ]

        np.testing.assert_allclose(
            dense_vector,
            [1.0, 0.0],
            atol=1e-6,
        )

        assert isinstance(sparse_vector, models.SparseVector)
        assert len(sparse_vector.indices) > 0
        assert len(sparse_vector.indices) == len(sparse_vector.values)
        assert np.isfinite(sparse_vector.values).all()

    finally:
        try:
            collections = client.get_collections().collections

            for collection in collections:
                if collection.name.startswith(f"{alias_name}_"):
                    client.delete_collection(collection.name)
        finally:
            client.close()