"""The read behind ``GET {L}/colours``: how many photos have no colours yet.

``photos_without_colours``: the partial index ``ix_photo_signals_no_colours`` holds only the ``photo_signals``
rows whose ``colours_read`` is false (the pattern of ``ix_photo_signals_blur``; PostgreSQL 18, "Partial Indexes",
https://www.postgresql.org/docs/18/indexes-partial.html), so the count reads those rows, each joined to its
``photo_state`` by primary key for the bin, and stops at ``cap`` + 1. Its cost follows the photos still
lacking colours (about none in the steady state, at most the cap), not the size of the library. A photo counts
when it is in the library (not in the bin) and its row holds NULL: the engine's ``signals`` branch writes the
row even when it fails (:mod:`src.services.curation.ingest_library`), so no photo is without a row.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import text


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

WITHOUT_COLOURS_SQL = (
    'SELECT count(*) FROM (SELECT 1 FROM photo_signals g '
    'JOIN photo_state s ON s.photo_key = g.photo_key '
    'WHERE g.project_id = :col_project AND NOT g.colours_read AND s.trashed_at IS NULL '
    'LIMIT :col_cap) t'
)


async def photos_without_colours(session: AsyncSession, project: uuid.UUID, cap: int) -> int:
    """The photos with no colours, at most ``cap + 1`` (one more than ``cap`` says "at least ``cap``")."""
    found = await session.execute(
        text(WITHOUT_COLOURS_SQL), {'col_project': project, 'col_cap': cap + 1}
    )
    return int(found.scalar_one())
