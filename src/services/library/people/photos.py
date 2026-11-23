"""A person's photos: the library list narrowed to the photos that hold a face of the person.

The person is one more term of the library filter (``person``, all of), so the page, its count and its
tiles are the library's own reads (:func:`src.services.library.query.build`) and the person's merged
persons are expanded at once by the filter's scope. The filter's scope resolves the person to the live end
of its merge chain, so an id merged away lists the photos of the person it was merged into, and a
deleted or forgotten person (no live end) is 404.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from src.db.queries.library_filter.objects import LibraryScope
from src.db.session import project_tx
from src.schemas.curation.library_organise import TimelinePhotos
from src.services.library import query, timeline
from src.services.library.people.listing import person_uuid, person_wire
from src.services.library.tiles import tiles_for
from src.services.rejections import rejection


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.schemas.curation.library_people import PersonPhotosQuery


async def list_person_photos(
    session: AsyncSession, project: uuid.UUID, person_id: str, q: PersonPhotosQuery
) -> TimelinePhotos:
    """One page of the person's photos in the library's default order and visibility, tiles
    included; the total follows the totals rule and is carried through the cursor (``bucket`` is
    empty: the person's photos are one list).

    Raises:
        RequestRejectedError: no such person (404).
        CursorError: the cursor is garbage or belongs to another list (400).
        ValueError, FilterNotMovedError: a malformed filter value (400).
    """
    f = timeline.filter_of(q)
    wanted = person_wire(person_uuid(person_id))
    listed = replace(f, person=(*(f.person or ()), wanted))
    spec = query.ListSpec(listed)
    async with project_tx(session, project):
        scope = await timeline.scope_for(session, project, listed)
        built = query.build(scope, spec)
        if not isinstance(scope, LibraryScope) or scope.person_keys.get(wanted) is None:
            raise rejection(404, 'not_found', f'no person {person_id!r} in this library')
        total = query.carried_total(q.cursor, built.sort.sort_id)
        if total is None:
            total = await query.count(session, scope, spec)
        page = await query.page_keys(
            session, scope, spec, cursor=q.cursor, limit=q.limit, carry=total.as_wire()
        )
        photos = await tiles_for(session, scope, page.photo_keys)
    return TimelinePhotos(bucket='', photos=photos, next_cursor=page.next_cursor, **total.as_wire())
