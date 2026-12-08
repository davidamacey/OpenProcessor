"""One page of tiles of a list: the count the cursor carries (or one count on the first page), the
page of keys, the tiles. Every route that lists photos of one ``ListSpec`` answers through here."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

from src.schemas.curation.library_moment import MomentPhotos, MomentTile
from src.schemas.curation.library_organise import PhotoTile, TimelinePhotos
from src.services.library import query
from src.services.library.tiles import keyed_tiles_for, tiles_for
from src.services.library.video import list_moments


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter.scope import FilterScope
    from src.domain.library_filter import LibraryFilterSpec


class CountedTiles(NamedTuple):
    """The tiles of one page, the cursor of the next and the wire fields of the total."""

    photos: list[PhotoTile]
    next_cursor: str | None
    total: dict[str, Any]


async def counted_tiles(
    session: AsyncSession,
    scope: FilterScope,
    spec: query.ListSpec,
    *,
    cursor: str | None,
    limit: int,
) -> CountedTiles:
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
    return CountedTiles(photos, page.next_cursor, total.as_wire())


async def tile_page(
    session: AsyncSession,
    scope: FilterScope,
    spec: query.ListSpec,
    *,
    bucket: str,
    cursor: str | None,
    limit: int,
) -> TimelinePhotos:
    """:func:`counted_tiles` as the answer of a timeline bucket.

    Raises:
        CursorError: the cursor is garbage or belongs to another list.
    """
    page = await counted_tiles(session, scope, spec, cursor=cursor, limit=limit)
    return TimelinePhotos(
        bucket=bucket, photos=page.photos, next_cursor=page.next_cursor, **page.total
    )


async def moment_tiles(
    session: AsyncSession,
    project_id: uuid.UUID,
    scope: FilterScope,
    spec: query.ListSpec,
    asked: LibraryFilterSpec,
    *,
    cursor: str | None,
    limit: int,
) -> tuple[list[MomentTile], str | None, dict[str, Any]]:
    """:func:`counted_tiles` with the moment of each video the list ``asked`` holds because of what is in it (a
    class, a person, a smart album's rule): one read for the page's videos. ``asked`` is the filter the person
    asked with, ``spec`` the list that was built from it. Returns the tiles, the next cursor and the total.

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
    keyed = await keyed_tiles_for(session, scope, page.photo_keys)
    spans = await list_moments.spans_for(
        session, scope, project_id, asked, list_moments.video_keys_of(keyed)
    )
    return list_moments.attach(keyed, spans), page.next_cursor, total.as_wire()


async def moment_page(
    session: AsyncSession,
    project_id: uuid.UUID,
    scope: FilterScope,
    spec: query.ListSpec,
    asked: LibraryFilterSpec,
    *,
    bucket: str,
    cursor: str | None,
    limit: int,
) -> MomentPhotos:
    """:func:`moment_tiles` as the answer of a bucket of photos."""
    photos, next_cursor, total = await moment_tiles(
        session, project_id, scope, spec, asked, cursor=cursor, limit=limit
    )
    return MomentPhotos(bucket=bucket, photos=photos, next_cursor=next_cursor, **total)
