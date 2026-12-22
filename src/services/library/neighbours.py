"""The photo before and after one, in the list the viewer was opened from.

``GET {L}/photos/{image_id}/neighbours`` names the list by ``context``. A list the library filter
describes (the timeline, a person, a place, a keyword, Hidden) is read by
:func:`src.services.library.timeline.neighbours` on the order's index, and so is ``album:<id>``,
the album in its own sort. The two lists no filter describes are read here: the ranked ``search`` (:func:`src.services.library.search.search_neighbours`)
and the photos taken along a ``track:<id>``, oldest first (the statement of the track's own page, at
most ``PHOTOS_ALONG_MAX`` photos, read once and walked in memory).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.project_context import project_api_base
from src.db.repos.library_track_reads import PHOTOS_ALONG_MAX, photos_along, track_by_id
from src.db.session import project_tx
from src.domain.derived_keys import cache_key
from src.domain.list_totals import Total
from src.domain.neighbour_window import around
from src.domain.wire_ids import WireIdError, to_uuid, to_wire
from src.schemas.curation.library_organise import PhotoNeighbours
from src.services.curation.image_facts import preview_url, thumbnail_url
from src.services.library import albums, search, timeline
from src.services.privacy.cover_redaction import covers_by_key, picture_of


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.schemas.curation.library_organise import NeighboursQuery

ALBUM = 'album'
SEARCH = 'search'
TRACK = 'track'


async def neighbours(
    session: AsyncSession,
    project_id: uuid.UUID,
    image_id: str,
    q: NeighboursQuery,
    encoder: search.TextEncoder,
) -> PhotoNeighbours:
    """The ``q.reach`` photos before and after ``image_id`` in ``q.context``, its position and the
    list's total.

    Raises:
        PhotoNotInLibraryError: the photo is not in the library (404).
        ValueError, FilterNotMovedError: an unknown context, a track the library does not hold, a
            malformed value or a pending field (400).
    """
    name, _, arg = q.context.partition(':')
    if name == ALBUM and arg:
        listed = await albums.neighbour_list(session, project_id, arg)
        return await timeline.neighbours(session, project_id, image_id, q, listed)
    if name == SEARCH and not arg:
        return await search.search_neighbours(session, project_id, image_id, q, encoder)
    if name == TRACK:
        return await track_neighbours(session, project_id, image_id, arg, q.reach)
    return await timeline.neighbours(session, project_id, image_id, q)


def _track_uuid(track_id: str) -> uuid.UUID:
    try:
        return to_uuid(track_id)
    except WireIdError as exc:
        msg = f'context: {track_id!r} is not a track id'
        raise ValueError(msg) from exc


async def track_neighbours(
    session: AsyncSession, project_id: uuid.UUID, image_id: str, track_id: str, reach: int
) -> PhotoNeighbours:
    """The ``reach`` photos before and after ``image_id`` among those taken along the track, oldest
    first. A photo taken elsewhere has no position and no neighbours.

    Raises:
        PhotoNotInLibraryError: ``image_id`` is not an id of a photo (404).
        ValueError: ``track_id`` is malformed or names no track of the library (400).
    """
    wanted = _track_uuid(track_id)
    try:
        own = to_wire(to_uuid(image_id))
    except WireIdError as exc:
        raise timeline.PhotoNotInLibraryError(image_id) from exc
    async with project_tx(session, project_id):
        row = await track_by_id(session, project_id, wanted)
        if row is None:
            msg = f'context: track {track_id!r} is not in this library'
            raise ValueError(msg)
        along = await photos_along(
            session,
            project_id,
            box=(row['min_lon'], row['min_lat'], row['max_lon'], row['max_lat']),
            start_utc=row['start_utc'],
            end_utc=row['end_utc'],
        )
        ids = [to_wire(r['image_id']) for r in along]
        total = Total(len(ids), capped=len(ids) >= PHOTOS_ALONG_MAX)
        if own not in ids:
            return PhotoNeighbours(before=[], after=[], position=None, **total.as_wire())
        at = ids.index(own)
        before_keys, after_keys = around([r['photo_key'] for r in along], at, reach)
        redactions = await covers_by_key(session, project_id, [*before_keys, *after_keys])
    kinds = [r['media_kind'] for r in along]
    prefix = project_api_base()
    keys = [cache_key(r['content_sha256'], r['imohash']) for r in along]
    urls = [thumbnail_url(prefix, wire, key) for wire, key in zip(ids, keys, strict=True)]
    previews = [preview_url(prefix, wire, key) for wire, key in zip(ids, keys, strict=True)]
    before, after = around(ids, at, reach)
    before_kinds, after_kinds = around(kinds, at, reach)
    before_urls, after_urls = around(urls, at, reach)
    before_previews, after_previews = around(previews, at, reach)
    return PhotoNeighbours(
        before=before,
        after=after,
        before_kinds=before_kinds,
        after_kinds=after_kinds,
        before_thumbnail_urls=before_urls,
        after_thumbnail_urls=after_urls,
        before_preview_urls=before_previews,
        after_preview_urls=after_previews,
        before_redactions=[picture_of(redactions[k]) for k in before_keys],
        after_redactions=[picture_of(redactions[k]) for k in after_keys],
        position=at,
        **total.as_wire(),
    )
