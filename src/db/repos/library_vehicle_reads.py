"""The library's vehicles: the live plate readings of the visible photos and videos grouped by their stored folded text.

An *entry* is one strict folded text (``box_state.text_fold`` of a photo's plate box, ``video_still_boxes.text_fold``
of a plate read on a vehicle track's best still); look-alike keys narrow a search and never merge two entries
(plan 15 section 4.6). The photos the library's list keeps are ``where`` (the project, the visibility list and the view
clauses of its exclusion rules, as every library list builds them); a video's plates are read through its own
``photo_state`` row, so a hidden or trashed video shows none.

Plan 15 section 4.5 measured the unnarrowed aggregate list at 1,000,000 plate boxes and 50,000 folds: 7.2 s for a first
page as the application role (a full hash join and a sort of every plate box). So the library lists the unnarrowed entries in
plate order only: a *fold page* walks ``ix_box_state_text`` and ``ix_video_still_boxes_text`` in order and stops by
``LIMIT`` (the keyset is the fold), and the statistics are then read for the page's folds alone (``fold = ANY``). The
aggregates (sightings, first and last seen, clearness) are read for a narrowed list: a search, whose entries the
service caps. Never ``OFFSET``. Every function runs inside the caller's ``project_tx``.

The nearby and together reads (Q4, Q5) take the identity's own sightings as arrays and read the other plates in the
same photo, the same video at the same time, or the same place.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final, Literal

from sqlalchemy import text


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

Kind = Literal['photo', 'video']

CLEAREST: Final = (
    "CASE WHEN bx.text_source = 'human' THEN 3 WHEN bx.text_choice = 'readers_agree' THEN 2 "
    "WHEN bx.text_tier = 'confident' THEN 1 ELSE 0 END"
)
"""How clear a photo's reading is: a person's own text, then both readers agreeing, then a confident tier."""
VIDEO_CLEAREST: Final = "CASE WHEN r.text_choice = 'readers_agree' THEN 2 WHEN r.text_tier = 'confident' THEN 1 ELSE 0 END"
"""The same for a video's reading (a video reading is never a person's text); the ranks are those of :data:`CLEAREST`."""

_PHOTO_JOIN: Final = (
    'FROM photo_state s JOIN items i ON i.photo_key = s.photo_key AND i.project_id = s.project_id '
    'JOIN box_state bx ON bx.item_key = i.item_key AND bx.project_id = s.project_id'
)
_VIDEO_JOIN: Final = (
    'FROM photo_state s JOIN video_still_boxes r ON r.photo_key = s.photo_key AND r.project_id = s.project_id '
    "AND r.source = 'region' "
    'LEFT JOIN video_object_tracks t ON t.photo_key = r.photo_key AND t.track_no = r.track_no '
    'AND t.project_id = r.project_id'
)


def fold_page_sql(kind: Kind, where: Sequence[str], *, after: bool) -> str:
    """The next folds of the plates of ``kind`` in plate order, at most ``:lim``, after ``:after`` when ``after``.

    A walk of the fold index in order with the library's visibility as a semi-join per row, grouped by fold, so the
    page ends by ``LIMIT`` and no aggregate sort runs over the library's plates."""
    if kind == 'photo':
        return (
            'SELECT bx.text_fold AS fold FROM box_state bx WHERE bx.project_id = :project '  # nosec B608  constant fragments; values are bound
            "AND bx.state <> 'rejected' AND bx.text_fold IS NOT NULL"
            f'{" AND bx.text_fold > :after" if after else ""} '
            'AND EXISTS (SELECT 1 FROM items i JOIN photo_state s ON s.photo_key = i.photo_key '
            f'AND s.project_id = i.project_id WHERE i.item_key = bx.item_key AND {" AND ".join(where)}) '
            'GROUP BY bx.text_fold ORDER BY bx.text_fold LIMIT :lim'
        )
    return (
        "SELECT r.text_fold AS fold FROM video_still_boxes r WHERE r.project_id = :project AND r.source = 'region' "  # nosec B608  constant fragments; values are bound
        f'AND r.text_fold IS NOT NULL{" AND r.text_fold > :after" if after else ""} '
        'AND EXISTS (SELECT 1 FROM photo_state s WHERE s.photo_key = r.photo_key '
        f'AND s.project_id = r.project_id AND {" AND ".join(where)}) '
        'GROUP BY r.text_fold ORDER BY r.text_fold LIMIT :lim'
    )


async def fold_page(
    session: AsyncSession,
    kind: Kind,
    where: Sequence[str],
    params: Mapping[str, Any],
    *,
    project: Any,
    after: str | None,
    limit: int,
) -> list[str]:
    """Up to ``limit`` folds of ``kind`` after ``after``, in plate order."""
    values: dict[str, Any] = {**params, 'project': project, 'lim': limit}
    if after is not None:
        values['after'] = after
    rows = await session.execute(text(fold_page_sql(kind, where, after=after is not None)), values)
    return [str(r.fold) for r in rows]


def stats_sql(kind: Kind, where: Sequence[str], selector: str) -> str:
    """The entries of ``kind`` the boxes ``selector`` keeps (a conjunct over ``bx`` or ``r``), among the photos
    ``where`` keeps: per fold the sightings, the distinct photos or videos, the first and last time seen, whether any
    has a place, and the clearest reading with its photo as the cover (ties go to the newest), at most ``:lim``."""
    if kind == 'photo':
        clear, source, alias, fold, order = (
            CLEAREST,
            _PHOTO_JOIN,
            'bx',
            'bx.text_fold',
            's.photo_key',
        )
        places = 's.lat IS NOT NULL'
        live = " AND bx.state <> 'rejected'"
        sight = 'bx.box_row_key'
    else:
        clear, source, alias, fold, order = (
            VIDEO_CLEAREST,
            _VIDEO_JOIN,
            'r',
            'r.text_fold',
            's.photo_key',
        )
        places = 't.best_lat IS NOT NULL'
        live = ''
        sight = 'r.still_box_key'
    best = f'ORDER BY {clear} DESC, {order} DESC'
    return (
        'WITH c AS ('  # nosec B608  constant fragments; values are bound
        f'SELECT {fold} AS vehicle, count(DISTINCT {sight}) AS sightings, count(DISTINCT s.photo_key) AS n, '
        'min(s.taken_local) AS first_seen, max(s.taken_local) AS last_seen, '
        f'bool_or({places}) AS has_places, '
        f'(array_agg({order} {best}))[1] AS cover_key, (array_agg({alias}.text {best}))[1] AS shown, '
        f'(array_agg({clear} {best}))[1] AS rank, '
        f'(array_agg({alias}.text_conf_char_min {best}))[1] AS conf '
        f'{source} WHERE {" AND ".join(where)}{live} AND {fold} IS NOT NULL AND {selector} '
        f'GROUP BY {fold} ORDER BY {fold} LIMIT :lim) '
        'SELECT c.vehicle, c.sightings, c.n, c.first_seen, c.last_seen, c.has_places, c.shown, c.rank, c.conf, '
        'c.cover_key, p.image_id AS cover_image_id, p.content_sha256, p.imohash '
        'FROM c JOIN photos p ON p.photo_key = c.cover_key ORDER BY c.vehicle'
    )


async def stats(
    session: AsyncSession,
    kind: Kind,
    where: Sequence[str],
    params: Mapping[str, Any],
    selector: str,
    *,
    limit: int,
) -> list[Mapping[str, Any]]:
    """The entries of ``kind`` that ``selector`` keeps (see :func:`stats_sql`); ``params`` carries the selector's own
    bound values."""
    rows = await session.execute(text(stats_sql(kind, where, selector)), {**params, 'lim': limit})
    return [dict(r) for r in rows.mappings()]


TOGETHER_PHOTOS: Final = text(
    'SELECT x.text_fold AS vehicle, count(DISTINCT m.ref) AS together, max(m.seen) AS last_together, '
    'max(x.text) AS shown FROM unnest(CAST(:photos AS bigint[]), CAST(:refs AS bigint[]), '
    'CAST(:seens AS timestamp[])) AS m(photo_key, ref, seen) '
    'JOIN items i ON i.photo_key = m.photo_key AND i.project_id = :project '
    'JOIN box_state x ON x.item_key = i.item_key AND x.project_id = :project '
    "WHERE x.state <> 'rejected' AND x.text_fold IS NOT NULL AND x.text_fold <> :vehicle "
    'GROUP BY x.text_fold'
)
"""Q4, photos: the other plates in the photos of the vehicle's latest sightings (``ix_items_photo_key``,
``uq_box_state_item_box``); ``refs`` are the sightings' own keys, so a photo with two plates of the vehicle counts each."""
TOGETHER_VIDEOS: Final = text(
    'SELECT r2.text_fold AS vehicle, count(DISTINCT m.ref) AS together, max(m.seen) AS last_together, '
    'max(r2.text) AS shown FROM unnest(CAST(:photos AS bigint[]), CAST(:refs AS bigint[]), '
    'CAST(:starts AS real[]), CAST(:ends AS real[]), CAST(:seens AS timestamp[])) '
    'AS m(photo_key, ref, start_s, end_s, seen) '
    'JOIN video_object_tracks t2 ON t2.photo_key = m.photo_key AND t2.project_id = :project '
    "JOIN video_still_boxes r2 ON r2.parent_still_box_key = t2.best_still_box_key AND r2.source = 'region' "
    'AND r2.text_fold IS NOT NULL AND r2.text_fold <> :vehicle '
    'WHERE t2.start_s <= m.end_s + CAST(:window AS real) AND t2.end_s >= m.start_s - CAST(:window AS real) '
    'GROUP BY r2.text_fold'
)
"""Q4, videos: the other plates read in the same video on a track whose time overlaps the vehicle's track within
``window`` seconds (``ix_video_object_tracks_class`` is not needed: the tracks of one video are its primary key's
range; the plates by ``ix_video_still_boxes_parent``)."""


async def together(
    session: AsyncSession,
    *,
    project: Any,
    vehicle: str,
    photo_rows: Mapping[str, Sequence[Any]],
    video_rows: Mapping[str, Sequence[Any]],
    window_s: float,
) -> list[Mapping[str, Any]]:
    """The plates seen with ``vehicle``: one row per other fold with how many of the vehicle's sightings it shared a
    photo or a moment of a video with, and the newest such time. ``photo_rows`` and ``video_rows`` are the sightings
    as arrays (``photos``, ``refs``, ``seens``, and ``starts``, ``ends`` for videos); either may be empty."""
    found: list[Mapping[str, Any]] = []
    base = {'project': project, 'vehicle': vehicle}
    if photo_rows['photos']:
        rows = await session.execute(TOGETHER_PHOTOS, {**base, **photo_rows})
        found.extend(dict(r) for r in rows.mappings())
    if video_rows['photos']:
        rows = await session.execute(TOGETHER_VIDEOS, {**base, **video_rows, 'window': window_s})
        found.extend(dict(r) for r in rows.mappings())
    return found


_PROBES: Final = (
    'unnest(CAST(:x1 AS double precision[]), CAST(:y1 AS double precision[]), '
    'CAST(:x2 AS double precision[]), CAST(:y2 AS double precision[])) WITH ORDINALITY AS p(x1, y1, x2, y2, n) '
    'CROSS JOIN LATERAL (SELECT box(point(p.x1, p.y1), point(p.x2, p.y2)) AS b) m'
)
"""The probe boxes, one per place: four arrays of corners (a ``box[]`` literal is delimited by semicolons, so a list of
boxes cannot be bound as text), numbered by ``n``."""
NEARBY_PER_PROBE: Final = 50
"""The most plate rows one place of the vehicle reads."""


def nearby_photos_sql(where: Sequence[str]) -> str:
    """The other plates photographed inside each probe box: the photos in the box by the definer read of the photo
    positions (``ix_photo_state_location`` past the row policy), the library's visibility on them."""
    return (
        'SELECT p.n AS probe, x.text_fold AS vehicle, x.text AS shown, x.lat, x.lon '  # nosec B608  constant fragments; values are bound
        f'FROM {_PROBES} CROSS JOIN LATERAL ('
        'SELECT x.text_fold, x.text, s.lat, s.lon FROM public.op_state_photos_in_box(m.b) AS h(photo_key) '
        'JOIN photo_state s ON s.photo_key = h.photo_key '
        'JOIN items i ON i.photo_key = s.photo_key AND i.project_id = s.project_id '
        'JOIN box_state x ON x.item_key = i.item_key AND x.project_id = s.project_id '
        "WHERE x.state <> 'rejected' AND x.text_fold IS NOT NULL AND x.text_fold <> :vehicle "
        f'AND {" AND ".join(where)} LIMIT :per) AS x'
    )


def nearby_videos_sql(where: Sequence[str]) -> str:
    """The other plates read on the video tracks whose best position lies inside each probe box (the definer read of
    ``ix_video_object_tracks_place``)."""
    return (
        'SELECT p.n AS probe, x.text_fold AS vehicle, x.text AS shown, x.lat, x.lon '  # nosec B608  constant fragments; values are bound
        f'FROM {_PROBES} CROSS JOIN LATERAL ('
        'SELECT r.text_fold, r.text, t.best_lat AS lat, t.best_lon AS lon '
        'FROM public.op_tracks_in_box(m.b) AS h(photo_key, track_no) '
        'JOIN video_object_tracks t ON t.photo_key = h.photo_key AND t.track_no = h.track_no '
        "JOIN video_still_boxes r ON r.parent_still_box_key = t.best_still_box_key AND r.source = 'region' "
        'JOIN photo_state s ON s.photo_key = t.photo_key AND s.project_id = t.project_id '
        f'WHERE r.text_fold IS NOT NULL AND r.text_fold <> :vehicle AND {" AND ".join(where)} LIMIT :per) AS x'
    )


async def nearby(
    session: AsyncSession,
    where: Sequence[str],
    params: Mapping[str, Any],
    *,
    vehicle: str,
    boxes: Sequence[tuple[float, float, float, float]],
) -> list[Mapping[str, Any]]:
    """The plates of other vehicles seen inside each of ``boxes`` (degree boxes ``(lon1, lat1, lon2, lat2)`` around the
    vehicle's places), in photos and videos, at most :data:`NEARBY_PER_PROBE` a place and kind. The caller keeps the
    rows within the radius by great-circle distance and counts the shared places."""
    values = {
        **params,
        **{name: [b[i] for b in boxes] for i, name in enumerate(('x1', 'y1', 'x2', 'y2'))},
        'vehicle': vehicle,
        'per': NEARBY_PER_PROBE,
    }
    found: list[Mapping[str, Any]] = []
    for statement in (nearby_photos_sql(where), nearby_videos_sql(where)):
        found.extend(dict(r) for r in (await session.execute(text(statement), values)).mappings())
    return found
