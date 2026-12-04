"""The writer of ``photo_colours``: the colours a photo clearly shows, up to three, with their strength.

A photo's colours are replaced as a set: a re-read can keep fewer colours than before, so the rows of
the photos in a batch are deleted by the primary key's first column (``photo_key``) and the kept colours
inserted again, two statements for the whole batch however many photos it holds (PostgreSQL 18, DELETE
and INSERT, https://www.postgresql.org/docs/18/sql-delete.html). A photo given no colours (none
prominent, or the branch did not count) loses its rows, so a photo with ``colours_read = false`` is in no
colour list. Callers hold the photos' locks and run in the bound project's transaction.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import delete

from src.db.models.gallery import PhotoColour
from src.db.repos.upserts import any_of, upsert_distinct


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.colours import ColourHit


async def replace_colours(
    session: AsyncSession, project_id: uuid.UUID, colours: Mapping[int, Sequence[ColourHit]]
) -> None:
    """Make the colours of each photo of ``colours`` (``photo_key`` to its kept colours, possibly none)
    exactly those given."""
    if not colours:
        return
    await session.execute(delete(PhotoColour).where(any_of(PhotoColour.photo_key, list(colours))))
    rows = [
        {'project_id': project_id, 'photo_key': key, 'colour': hit.index, 'strength': hit.strength}
        for key, hits in colours.items()
        for hit in hits
    ]
    if rows:
        await upsert_distinct(session, PhotoColour, rows, key=('photo_key', 'colour'))
