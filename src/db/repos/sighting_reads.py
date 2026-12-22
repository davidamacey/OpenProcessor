"""The sightings of one vehicle: where and when one plate (one strict folded text) was read, in photos and in videos
(plan 15 section 4.5, queries Q2 and Q3).

A sighting is no row: a *photo* sighting is a live plate box of a visible photo (``photo_state`` -> ``items`` ->
``box_state``, time and place from ``photo_state``); a *video* sighting is a plate reading on a vehicle track's best still
(``video_still_boxes`` of source ``region`` -> its track, time and place from ``video_object_tracks``, the place being
the track's ``best_*`` position). Both are found by the fold's equality (``ix_box_state_text``,
``ix_video_still_boxes_text``), so the rows read are the vehicle's own, at most :data:`SIGHTINGS_MAX` (a vehicle with
more says to narrow by time). The two kinds are ordered by ``(seen, kind, ref)`` (``kind`` ``p`` before ``v``, ``ref``
the box's state row key or the still box key; a typed plate has a state row and no region box), each statement is a
page of its kind, and the caller merges the two. The keyset is written out as ``seen < :a OR (seen = :a AND ...)``, never
a row comparison (``scripts/codegen/check_rls_leakproof.py``).
Every function runs inside the caller's ``project_tx``; ``where`` is the library's visibility list over ``photo_state s``.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import text


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

SIGHTINGS_MAX: Final = 20_000
"""The most sightings one vehicle's list or map reads; a vehicle with more is narrowed by time."""
NEVER: Final = dt.datetime.fromisoformat('0001-01-01T00:00:00')
"""The time a sighting with no clock sorts by: before every dated one."""
PHOTO: Final = 'p'
VIDEO: Final = 'v'

SEEN_PHOTO: Final = "coalesce(s.taken_utc, TIMESTAMP '0001-01-01')"
SEEN_VIDEO: Final = "coalesce(t.start_utc AT TIME ZONE 'UTC', s.taken_utc, TIMESTAMP '0001-01-01')"

_PHOTO_FROM: Final = (
    'FROM photo_state s JOIN items i ON i.photo_key = s.photo_key AND i.project_id = s.project_id '
    'JOIN box_state bx ON bx.item_key = i.item_key AND bx.project_id = s.project_id '
    'JOIN photos p ON p.photo_key = s.photo_key'
)
_VIDEO_FROM: Final = (
    'FROM photo_state s JOIN video_still_boxes r ON r.photo_key = s.photo_key AND r.project_id = s.project_id '
    "AND r.source = 'region' "
    'JOIN video_object_tracks t ON t.photo_key = r.photo_key AND t.track_no = r.track_no '
    'AND t.project_id = r.project_id '
    'JOIN video_frames f ON f.video_frame_key = r.video_frame_key '
    'JOIN photos p ON p.photo_key = s.photo_key'
)
_PHOTO_COLUMNS: Final = (
    "'p' AS kind, bx.box_row_key AS ref, s.photo_key, p.image_id, p.content_sha256, p.imohash, i.crop_id, bx.box_id, "
    'bx.bbox, bx.text, bx.text_tier, bx.text_source, bx.text_choice, bx.text_disagreement, bx.text_reader, '
    f'{SEEN_PHOTO} AS seen, s.taken_local, s.lat, s.lon'
)
_TEXTS: Final = (
    ', (SELECT jsonb_object_agg(x.reader, x.text) FROM box_texts x WHERE x.box_key = bx.box_key '
    "AND x.project_id = :project AND x.reader IN ('line_reader', 'ocr') AND x.text IS NOT NULL) AS texts"
)
_VIDEO_COLUMNS: Final = (
    "'v' AS kind, r.still_box_key AS ref, s.photo_key, p.image_id, p.content_sha256, p.imohash, r.track_no, "
    'r.box AS bbox, r.text, r.text_tier, r.text_choice, r.text_disagreement, r.text_reader, '
    f'{SEEN_VIDEO} AS seen, s.taken_local, t.best_lat AS lat, t.best_lon AS lon, t.start_s, t.end_s, t.best_t_s, '
    'f.t_s AS still_t_s, f.still_key IS NOT NULL AS still_kept'
)
_VIDEO_TEXTS: Final = (
    ', (SELECT jsonb_object_agg(x.reader, x.text) FROM still_box_texts x WHERE x.still_box_key = r.still_box_key '
    'AND x.project_id = :project AND x.text IS NOT NULL) AS texts'
)


def _kind_parts(kind: str) -> tuple[str, str, str, str, str, str]:
    """``(from, columns, texts, seen, ref, fold column)`` of the statement of one kind."""
    if kind == PHOTO:
        return _PHOTO_FROM, _PHOTO_COLUMNS, _TEXTS, SEEN_PHOTO, 'bx.box_row_key', 'bx'
    return _VIDEO_FROM, _VIDEO_COLUMNS, _VIDEO_TEXTS, SEEN_VIDEO, 'r.still_box_key', 'r'


def _conditions(
    kind: str,
    where: Sequence[str],
    *,
    newest: bool,
    after: bool,
    seen_from: bool,
    seen_to: bool,
    positioned: bool,
) -> str:
    _from, _columns, _texts, seen, ref, alias = _kind_parts(kind)
    live = " AND bx.state <> 'rejected'" if kind == PHOTO else ''
    out = f'{" AND ".join(where)} AND {alias}.project_id = :project AND {alias}.text_fold = :vehicle{live}'
    if positioned:
        out += ' AND s.lat IS NOT NULL' if kind == PHOTO else ' AND t.best_lat IS NOT NULL'
    if seen_from:
        out += f' AND {seen} >= :seen_from'
    if seen_to:
        out += f' AND {seen} <= :seen_to'
    if after:
        op = '<' if newest else '>'
        out += (
            f' AND ({seen} {op} :after_seen OR ({seen} = :after_seen AND (CAST(:kind AS text) {op} :after_kind '
            f'OR (CAST(:kind AS text) = :after_kind AND {ref} {op} :after_ref))))'
        )
    return out


def sightings_sql(
    kind: str,
    where: Sequence[str],
    *,
    newest: bool,
    after: bool,
    seen_from: bool,
    seen_to: bool,
    positioned: bool = False,
    texts: bool = True,
) -> str:
    """The sightings of one ``kind`` of the vehicle ``:vehicle`` among the photos ``where`` keeps, ordered by
    ``(seen, ref)``, at most ``:lim``. ``after`` adds the keyset after ``:after_seen``, ``:after_kind`` and
    ``:after_ref``; ``seen_from`` and ``seen_to`` the bounds ``:seen_from`` and ``:seen_to``; ``positioned`` keeps the
    sightings with a position; ``texts`` adds the readers' own texts."""
    source, columns, reader_texts, seen, ref, _alias = _kind_parts(kind)
    direction = 'DESC' if newest else 'ASC'
    conditions = _conditions(
        kind,
        where,
        newest=newest,
        after=after,
        seen_from=seen_from,
        seen_to=seen_to,
        positioned=positioned,
    )
    return (
        f'SELECT {columns}{reader_texts if texts else ""} {source} WHERE {conditions} '  # nosec B608  constant fragments; values are bound
        f'ORDER BY {seen} {direction}, {ref} {direction} LIMIT :lim'
    )


def count_sql(kind: str, where: Sequence[str], *, seen_from: bool, seen_to: bool) -> str:
    """How many sightings of ``kind`` the vehicle has, counted up to ``:lim``."""
    source, _columns, _texts, _seen, _ref, _alias = _kind_parts(kind)
    conditions = _conditions(
        kind,
        where,
        newest=True,
        after=False,
        seen_from=seen_from,
        seen_to=seen_to,
        positioned=False,
    )
    return f'SELECT count(*) FROM (SELECT 1 {source} WHERE {conditions} LIMIT :lim) c'  # nosec B608  constant fragments; values are bound


async def sightings(
    session: AsyncSession,
    kind: str,
    where: Sequence[str],
    params: Mapping[str, Any],
    *,
    project: Any,
    vehicle: str,
    limit: int,
    newest: bool = True,
    seen_from: dt.datetime | None = None,
    seen_to: dt.datetime | None = None,
    after: tuple[dt.datetime, str, int] | None = None,
    positioned: bool = False,
    texts: bool = True,
) -> list[Mapping[str, Any]]:
    """Up to ``limit`` sightings of ``kind`` of the vehicle, after ``after`` (``(seen, kind, ref)`` of the last one
    served)."""
    values: dict[str, Any] = {
        **params,
        'project': project,
        'vehicle': vehicle,
        'lim': limit,
        'kind': kind,
    }
    if seen_from is not None:
        values['seen_from'] = seen_from
    if seen_to is not None:
        values['seen_to'] = seen_to
    if after is not None:
        values.update(after_seen=after[0], after_kind=after[1], after_ref=after[2])
    statement = sightings_sql(
        kind,
        where,
        newest=newest,
        after=after is not None,
        seen_from=seen_from is not None,
        seen_to=seen_to is not None,
        positioned=positioned,
        texts=texts,
    )
    rows = await session.execute(text(statement), values)
    return [dict(r) for r in rows.mappings()]


async def count_sightings(
    session: AsyncSession,
    where: Sequence[str],
    params: Mapping[str, Any],
    *,
    project: Any,
    vehicle: str,
    seen_from: dt.datetime | None = None,
    seen_to: dt.datetime | None = None,
) -> int:
    """The vehicle's sightings in photos and videos, counted up to :data:`SIGHTINGS_MAX` plus one."""
    values: dict[str, Any] = {
        **params,
        'project': project,
        'vehicle': vehicle,
        'lim': SIGHTINGS_MAX + 1,
    }
    if seen_from is not None:
        values['seen_from'] = seen_from
    if seen_to is not None:
        values['seen_to'] = seen_to
    total = 0
    for kind in (PHOTO, VIDEO):
        statement = count_sql(
            kind, where, seen_from=seen_from is not None, seen_to=seen_to is not None
        )
        total += int(
            (await session.execute(text(statement), {**values, 'kind': kind})).scalar_one()
        )
    return total
