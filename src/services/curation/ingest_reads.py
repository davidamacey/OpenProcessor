"""Read-side queries over the record for the ingest routes: the recent-ingest summary
(``GET /ingest/status``) and the already-ingested identifier lookup (``POST /ingest/path_lookup``)."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from src.clients import photo_path_keys
from src.config.project_context import current_project_id
from src.db.repos import library_hidden, photo_state, photos
from src.db.session import project_tx


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


async def ingest_summary(session: AsyncSession, run_id: str | None) -> dict[str, Any]:
    """Counts of the stored photos grouped by source and by day (the last 14 days).

    ``run_id`` scopes everything to the photos of that ingest run (``photos.ingest_run_tag``, set
    by ``POST /ingest/upload``'s ``run_id`` field). A database failure propagates.
    """
    project_id = current_project_id()
    async with project_tx(session, project_id):
        return await photos.ingest_summary(session, project_id, run_id)


def _keys_of(identifiers: list[str]) -> dict[str, str]:
    """The storage key of each identifier that names a file of a source folder: the absolute path a walker
    knows the file by. An identifier outside every source root (a client id, an object reference) has none."""
    keys: dict[str, str] = {}
    for identifier in identifiers:
        if not identifier.startswith('/'):
            continue
        try:
            keys[identifier] = photo_path_keys.file_key(identifier)
        except photo_path_keys.UnservablePathError:
            continue
    return keys


async def known_image_paths(session: AsyncSession, identifiers: list[str]) -> dict[str, str]:
    """The requested identifiers the project already stores, mapped to their ``image_id``.

    An identifier is the ``source_identifier`` a photo's ingest request named (an upload's client identifier,
    an object reference), or the absolute path of a file of a source folder: a photo read in place from a
    folder is stored under the key of its file (``storage_key``) and names no identifier. A client identifier
    wins over the key of the same string. A library does not answer the id of a photo it has trashed or
    hidden: the route would tell a client who knows an identifier which hidden photo it is (an ingest itself
    still finds the photo by its content).
    """
    project_id = current_project_id()
    keys = await asyncio.to_thread(_keys_of, identifiers)
    async with project_tx(session, project_id):
        found = await photos.known_source_identifiers(session, project_id, identifiers)
        if keys:
            at_keys = await photos.known_storage_keys(session, project_id, keys.values())
            for identifier, key in keys.items():
                if identifier not in found and key in at_keys:
                    found[identifier] = at_keys[key]
        if found and await photo_state.is_library(session, project_id):
            hidden = await library_hidden.hidden_wire_ids(
                session, project_id, 'image', found.values()
            )
            return {k: v for k, v in found.items() if v not in hidden}
        return found
