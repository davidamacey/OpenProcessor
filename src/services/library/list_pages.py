"""One page of tiles of a list: the count the cursor carries (or one count on the first page), the
page of keys, the tiles. Every route that lists photos of one ``ListSpec`` answers through here."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.schemas.curation.library_organise import TimelinePhotos
from src.services.library import query
from src.services.library.tiles import tiles_for


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter.scope import FilterScope


async def tile_page(
    session: AsyncSession,
    scope: FilterScope,
    spec: query.ListSpec,
    *,
    bucket: str,
    cursor: str | None,
    limit: int,
) -> TimelinePhotos:
    """The page after ``cursor`` of the list ``spec`` (inside the caller's ``project_tx``), with the
    total of the totals rule carried through the cursor.

    Raises:
        CursorError: the cursor is garbage or belongs to another list.
    """
    sort_id = query.build(scope, spec).sort.sort_id
    total = query.carried_total(cursor, sort_id)
    if total is None:
        total = await query.count(session, scope, spec)
    page = await query.page_keys(
        session, scope, spec, cursor=cursor, limit=limit, carry=total.as_wire()
    )
    photos = await tiles_for(session, scope, page.photo_keys)
    return TimelinePhotos(
        bucket=bucket, photos=photos, next_cursor=page.next_cursor, **total.as_wire()
    )
