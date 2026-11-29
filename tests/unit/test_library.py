"""Unit tests for document library updates and rollback."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from pairrotly import library


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "data"
    directory.mkdir()
    monkeypatch.setattr(library, "DATA_DIR", directory)
    return directory


@pytest.fixture
def index_operations(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock]:
    rebuild = Mock()
    set_active = Mock()
    monkeypatch.setattr(library, "get_active_collection", Mock(return_value="previous"))
    monkeypatch.setattr(library, "rebuild_knowledge_base", rebuild)
    monkeypatch.setattr(library, "set_active_collection", set_active)
    return rebuild, set_active


def test_existing_documents_filters_supported_files(data_dir: Path) -> None:
    (data_dir / "document.txt").write_text("Content", encoding="utf-8")
    (data_dir / "report.PDF").touch()
    (data_dir / "metadata.json").touch()
    (data_dir / "folder.pdf").mkdir()

    assert [path.name for path in library.existing_documents()] == [
        "document.txt", "report.PDF"
    ]


@pytest.mark.parametrize("filename", ["../document.txt", "folder/document.pdf", "document.csv", ""])
def test_rejects_invalid_filenames(data_dir: Path, filename: str) -> None:
    assert library.validate_document_limits([filename]) is not None


def test_rejects_duplicate_names(data_dir: Path) -> None:
    assert library.validate_document_limits(["report.txt", "REPORT.TXT"]) is not None


def test_rejects_existing_file_unless_queued_for_removal(data_dir: Path) -> None:
    (data_dir / "report.txt").touch()

    assert library.validate_document_limits(["report.txt"]) is not None
    assert library.validate_document_limits(["report.txt"], ["report.txt"]) is None


def test_rejects_unknown_deletion(data_dir: Path) -> None:
    assert library.validate_document_limits([], ["missing.txt"]) is not None


def test_enforces_upload_and_library_limits(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(library, "MAX_FILES_PER_UPLOAD", 1)
    monkeypatch.setattr(library, "MAX_LIBRARY_FILES", 1)
    (data_dir / "old.txt").touch()

    assert library.validate_document_limits(["a.txt", "b.txt"]) is not None
    assert library.validate_document_limits(["a.txt"]) is not None
    assert library.validate_document_limits(["a.txt"], ["old.txt"]) is None


def test_update_replaces_document_and_rebuilds(
    data_dir: Path, index_operations: tuple[Mock, Mock]
) -> None:
    rebuild, set_active = index_operations
    (data_dir / "report.txt").write_bytes(b"Old content")

    result = library.apply_document_changes(
        [("report.txt", b"New content")], ["report.txt"]
    )

    assert result is True
    assert (data_dir / "report.txt").read_bytes() == b"New content"
    assert sorted(path.name for path in data_dir.iterdir()) == ["report.txt"]
    rebuild.assert_called_once_with()
    set_active.assert_not_called()


def test_removing_last_document_clears_alias(
    data_dir: Path, index_operations: tuple[Mock, Mock]
) -> None:
    rebuild, set_active = index_operations
    (data_dir / "report.txt").touch()

    assert library.apply_document_changes([], ["report.txt"]) is False
    assert list(data_dir.iterdir()) == []
    rebuild.assert_not_called()
    set_active.assert_called_once_with(None)


def test_failed_rebuild_restores_files_and_alias(
    data_dir: Path, index_operations: tuple[Mock, Mock]
) -> None:
    rebuild, set_active = index_operations
    rebuild.side_effect = RuntimeError("Rebuild failed")
    (data_dir / "report.txt").write_bytes(b"Old content")

    with pytest.raises(RuntimeError, match="Rebuild failed"):
        library.apply_document_changes([("report.txt", b"New content"), ("other.txt", b"Other")], ["report.txt"])

    assert (data_dir / "report.txt").read_bytes() == b"Old content"
    assert sorted(path.name for path in data_dir.iterdir()) == ["report.txt"]
    set_active.assert_called_once_with("previous")


def test_failed_clear_restores_last_document(
    data_dir: Path, index_operations: tuple[Mock, Mock]
) -> None:
    rebuild, set_active = index_operations
    set_active.side_effect = [RuntimeError("Clear failed"), None]
    (data_dir / "report.txt").write_bytes(b"Content")

    with pytest.raises(RuntimeError, match="Clear failed"):
        library.apply_document_changes([], ["report.txt"])

    assert (data_dir / "report.txt").read_bytes() == b"Content"
    assert [call.args for call in set_active.call_args_list] == [(None,), ("previous",)]
    rebuild.assert_not_called()


def test_invalid_update_does_not_touch_index(
    data_dir: Path, index_operations: tuple[Mock, Mock]
) -> None:
    rebuild, set_active = index_operations
    (data_dir / "report.txt").write_bytes(b"Original")

    with pytest.raises(ValueError, match="already exist"):
        library.apply_document_changes([("report.txt", b"Replacement")], [])

    assert (data_dir / "report.txt").read_bytes() == b"Original"
    rebuild.assert_not_called()
    set_active.assert_not_called()
