"""Read-side queries over the record for the ingest routes: the recent-ingest summary
(``GET /ingest/status``) and the already-ingested identifier lookup (``POST /ingest/path_lookup``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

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


async def known_image_paths(session: AsyncSession, identifiers: list[str]) -> dict[str, str]:
    """The requested client identifiers the project already stores, mapped to their ``image_id``.

    A photo's identifier is the ``source_identifier`` its ingest request named (an upload's client
    identifier, an object reference). The record keeps no server path (the wire serves none), so a
    path ingest that named no identifier is not found here; its bytes answer ``duplicate`` when it
    is sent again. A library does not answer the id of a photo it has trashed or hidden: the route
    would tell a client who knows an identifier which hidden photo it is (an ingest itself still
    finds the photo by its content).
    """
    project_id = current_project_id()
    async with project_tx(session, project_id):
        found = await photos.known_source_identifiers(session, project_id, identifiers)
        if found and await photo_state.is_library(session, project_id):
            hidden = await library_hidden.hidden_wire_ids(
                session, project_id, 'image', found.values()
            )
            return {k: v for k, v in found.items() if v not in hidden}
        return found
