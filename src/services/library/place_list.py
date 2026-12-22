"""``GET {L}/places``: the places of the library as a drill-down, country then region then town.

The level ``point`` lists the landmarks (``point:<GERS id>``) the photos were taken near.
Each entry says how many of the photos the library filter keeps were taken there and shows the most
recently added of them as its cover. The key is the value the ``place`` filter takes, so a tap on an
entry is a filter. Under the project's ``drop`` policy there are no places, and under ``store_coarse``
no towns and no landmarks, whatever the rows still hold. ``total`` is the number of places at the level
(not photos).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.project_context import project_api_base
from src.db.repos import library_place_reads as reads, photo_reads
from src.db.session import project_tx
from src.domain.country_names import country_name
from src.domain.location_policy import DEFAULT_LOCATION_POLICY, serves_places, serves_towns
from src.domain.place_keys import POINT_PREFIX, parse_place_key, parse_point_key
from src.domain.points_of_interest import UNKNOWN_POINT
from src.schemas.curation.library_browse import PlaceEntry, Places, PlacesQuery
from src.services.curation.image_facts import picture_thumbnail_url
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.library import query, timeline
from src.services.privacy.cover_redaction import cover_of, covers_by_key, served


if TYPE_CHECKING:
    import uuid
    from typing import Any, Literal

    from sqlalchemy.ext.asyncio import AsyncSession

_TOWN_LEVELS = ('locality', 'point')
"""The levels finer than a region: listed under the location policy ``store`` only."""
_ALLOWED = {
    'admin1': ('country',),
    'locality': ('country', 'admin1'),
    'point': ('country', 'admin1'),
}


def _parent(q: PlacesQuery) -> tuple[Literal['country', 'admin1'] | None, dict[str, Any]]:
    """The level of the parent place and its bound parts; raises ``ValueError`` for a parent the
    level cannot have."""
    if q.parent is None:
        return None, {}
    if q.level == 'country':
        msg = 'parent: a country list has no parent place'
        raise ValueError(msg)
    parsed = parse_place_key(q.parent)
    allowed = _ALLOWED[q.level]
    if parsed.level not in allowed:
        msg = f'parent: a {q.level} list is drilled into from a {" or ".join(allowed)}, not a {parsed.level}'
        raise ValueError(msg)
    if parsed.level == 'country':
        return 'country', {'place_country': parsed.country}
    return 'admin1', {'place_country': parsed.country, 'place_admin1': parsed.admin1}


def _after(cursor: str | None, sort_id: str) -> tuple[int, str] | None:
    if cursor is None:
        return None
    n, key = decode_cursor(cursor, sort_id=sort_id)
    if not isinstance(n, int) or isinstance(n, bool) or not isinstance(key, str):
        msg = 'cursor is not one this route served'
        raise CursorError(msg)
    return n, key


async def places(session: AsyncSession, project_id: uuid.UUID, q: PlacesQuery) -> Places:
    """One page of the places at ``q.level`` under the filter of ``q``.

    Raises:
        CursorError, FilterNotMovedError, ValueError: a foreign cursor, a pending filter field or a
            malformed value or parent (400).
    """
    parent, values = _parent(q)
    f = timeline.filter_of(q)
    sort_id = f'places:{q.level}:{q.parent or ""}'
    after = _after(q.cursor, sort_id)
    async with project_tx(session, project_id):
        scope = await timeline.scope_for(session, project_id, f)
        policy = scope.location_policy or DEFAULT_LOCATION_POLICY
        if not (serves_towns if q.level in _TOWN_LEVELS else serves_places)(policy):
            return Places(level=q.level, places=[], next_cursor=None, total=0)
        built = query.build(scope, query.ListSpec(f))
        groups = await reads.place_groups(
            session,
            q.level,
            built.where,
            built.params,
            parent=parent,
            after=after,
            limit=q.limit + 1,
            values=values,
        )
        page = groups[: q.limit]
        covers = await photo_reads.pin_pictures(session, [g.cover_key for g in page])
        redactions = await covers_by_key(session, project_id, [g.cover_key for g in page])
        names = (
            await reads.admin1_names(session, _admin1_pairs(page)) if q.level == 'admin1' else {}
        )
        points = (
            await reads.point_names(session, [_point_id(g.key) for g in page])
            if q.level == 'point'
            else {}
        )
    prefix = project_api_base()
    entries = [
        PlaceEntry(
            key=g.key,
            name=_name(g, names, points),
            photo_count=g.n,
            cover_url=picture_thumbnail_url(prefix, covers[g.cover_key])
            if g.cover_key in covers
            else None,
            **served(cover_of(redactions, g.cover_key)),
        )
        for g in page
    ]
    last = page[-1] if len(groups) > q.limit else None
    return Places(
        level=q.level,
        places=entries,
        next_cursor=None if last is None else encode_cursor(sort_id, [last.n, last.key]),
        total=groups[0].groups if groups else 0,
    )


def _admin1_pairs(page: list[reads.PlaceGroup]) -> list[tuple[str, str]]:
    parsed = [parse_place_key(g.key) for g in page]
    return [(k.country, k.admin1) for k in parsed if k.country and k.admin1]


def _point_id(key: str) -> uuid.UUID:
    found = parse_point_key(key)
    assert found is not None  # the point level builds only point keys
    return found


def _name(
    group: reads.PlaceGroup, admin1: dict[tuple[str, str], str], points: dict[uuid.UUID, str]
) -> str:
    if group.key.startswith(POINT_PREFIX):
        return points.get(_point_id(group.key), UNKNOWN_POINT)
    parsed = parse_place_key(group.key)
    if parsed.level == 'country':
        return country_name(parsed.country or '')
    if parsed.level == 'admin1':
        return admin1.get((parsed.country or '', parsed.admin1 or ''), parsed.admin1 or '')
    return group.name or group.key
