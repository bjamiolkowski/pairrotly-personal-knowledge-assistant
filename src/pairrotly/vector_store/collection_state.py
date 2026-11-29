"""Manage the active Qdrant collection alias."""

from qdrant_client import QdrantClient, models

from pairrotly.vector_store import qdrant_store


def _find_alias_target(client: QdrantClient, alias_name: str) -> str | None:
    for alias in client.get_aliases().aliases:
        if alias.alias_name == alias_name:
            return alias.collection_name
    return None


def get_active_collection() -> str | None:
    """Return the physical collection behind the configured alias, if any."""
    client = qdrant_store.create_qdrant_client()
    try:
        return _find_alias_target(client, qdrant_store.QDRANT_COLLECTION_NAME)
    finally:
        client.close()


def set_active_collection(collection_name: str | None) -> None:
    """Atomically switch or remove the alias without deleting collections."""
    client = qdrant_store.create_qdrant_client()
    alias_name = qdrant_store.QDRANT_COLLECTION_NAME

    try:
        previous = _find_alias_target(client, alias_name)
        if previous == collection_name:
            return

        operations = []
        if previous is not None:
            operations.append(
                models.DeleteAliasOperation(
                    delete_alias=models.DeleteAlias(alias_name=alias_name)
                )
            )
        if collection_name is not None:
            operations.append(
                models.CreateAliasOperation(
                    create_alias=models.CreateAlias(
                        collection_name=collection_name,
                        alias_name=alias_name,
                    )
                )
            )

        if not client.update_collection_aliases(
            change_aliases_operations=operations,
        ):
            raise RuntimeError("Could not update the active collection alias.")
    finally:
        client.close()
