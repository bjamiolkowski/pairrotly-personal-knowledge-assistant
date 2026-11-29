"""Manage document files and their searchable knowledge base."""

import logging
import shutil
import tempfile
from pathlib import Path
from threading import Lock

from pairrotly.config import DATA_DIR, MAX_FILES_PER_UPLOAD, MAX_LIBRARY_FILES
from pairrotly.indexing.knowledge_base import rebuild_knowledge_base
from pairrotly.vector_store.collection_state import (
    get_active_collection,
    set_active_collection,
)


logger = logging.getLogger(__name__)
SUPPORTED_EXTENSIONS = {".pdf", ".txt"}
_update_lock = Lock()


def existing_documents() -> list[Path]:
    """List supported documents in the local library."""
    if not DATA_DIR.is_dir():
        return []

    return sorted(
        path
        for path in DATA_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def validate_document_limits(
    uploaded_names: list[str],
    pending_deletions: list[str] | None = None,
) -> str | None:
    """Check filenames and library limits after the proposed changes."""
    saved = existing_documents()
    remove_names = set(pending_deletions or [])

    if not remove_names.issubset({path.name for path in saved}):
        return "The document list has changed. Refresh and try again."

    if len(uploaded_names) > MAX_FILES_PER_UPLOAD:
        return f"You can select up to {MAX_FILES_PER_UPLOAD} files at a time."

    remaining = [path for path in saved if path.name not in remove_names]
    if len(remaining) > MAX_LIBRARY_FILES:
        return f"Your library can contain up to {MAX_LIBRARY_FILES} documents."

    incoming_names = []
    for filename in uploaded_names:
        if (
            not filename
            or any(char in filename for char in ("/", "\\", ":", "\x00"))
            or Path(filename).suffix.lower() not in SUPPORTED_EXTENSIONS
        ):
            return "Only PDF and TXT filenames are supported."
        incoming_names.append(filename.casefold())

    if len(incoming_names) != len(set(incoming_names)):
        return "Your selection contains duplicate filenames."

    saved_names = {path.name.casefold() for path in remaining}
    if saved_names.intersection(incoming_names):
        return "One or more selected documents already exist in your library."

    free_slots = MAX_LIBRARY_FILES - len(remaining)
    if len(uploaded_names) > free_slots:
        return (
            f"Your library can contain up to {MAX_LIBRARY_FILES} documents. "
            f"You have {free_slots} free slots after the planned changes."
        )

    return None


def apply_document_changes(
    uploads: list[tuple[str, bytes]],
    pending_deletions: list[str],
) -> bool:
    """Update document files and the active index, restoring them on failure."""
    with _update_lock:
        return _apply_document_changes(uploads, pending_deletions)


def _apply_document_changes(
    uploads: list[tuple[str, bytes]],
    pending_deletions: list[str],
) -> bool:
    error = validate_document_limits(
        [filename for filename, _ in uploads],
        pending_deletions,
    )
    if error:
        raise ValueError(error)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    saved = {path.name: path for path in existing_documents()}
    previous_collection = get_active_collection()

    # Keep backups on the same filesystem and outside the supported file types.
    backup_dir = Path(tempfile.mkdtemp(prefix=".pairrotly-update-", dir=DATA_DIR))
    moved_documents: list[tuple[Path, Path]] = []
    created_documents: list[Path] = []
    index_update_started = False
    remove_backup = False

    try:
        for filename in dict.fromkeys(pending_deletions):
            original = saved[filename]
            parked = backup_dir / f"{filename}.bak"
            original.replace(parked)
            moved_documents.append((parked, original))

        for filename, content in uploads:
            destination = DATA_DIR / filename
            # Never overwrite an unexpected file.
            with destination.open("xb") as file:
                created_documents.append(destination)
                file.write(content)

        has_documents = bool(existing_documents())
        index_update_started = True
        if has_documents:
            rebuild_knowledge_base()
        else:
            set_active_collection(None)

        remove_backup = True
        return has_documents

    except BaseException:
        # Attempt both rollback operations even if one of them fails.
        rollback_failed = False
        try:
            for destination in created_documents:
                destination.unlink(missing_ok=True)
            for parked, original in moved_documents:
                parked.replace(original)
        except Exception:
            rollback_failed = True
            logger.exception("Could not restore the previous document files")

        if index_update_started:
            try:
                set_active_collection(previous_collection)
            except Exception:
                rollback_failed = True
                logger.exception("Could not restore the previous collection alias")

        if rollback_failed:
            logger.error("Recovery directory retained at %s", backup_dir)
            raise RuntimeError(
                "Knowledge base update and rollback both failed. "
                "Inspect the server logs before continuing."
            ) from None

        remove_backup = True
        raise

    finally:
        if remove_backup:
            try:
                shutil.rmtree(backup_dir)
            except OSError:
                logger.warning("Could not remove the temporary backup directory", exc_info=True)
