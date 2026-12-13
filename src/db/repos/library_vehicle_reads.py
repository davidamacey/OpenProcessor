"""The library's vehicles: the live plate readings of the visible photos grouped by their folded text.

One statement builds the page. It groups the live boxes with a text (``ix_box_state_text`` walks them by
their fold, ``items`` then ``photo_state`` are probed by key) over the photos the library's list keeps
(``where``: the project, the visibility list and the view clauses of its exclusion rules, as every library
list builds them), keeps the photo with the clearest reading as the cover and reads the cover's image id by
its primary key. The keyset is written on the aggregate (``HAVING``-free: it filters the grouped rows), never
``OFFSET``. Every function runs inside the caller's ``project_tx``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final, Literal

from sqlalchemy import text


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

Sort = Literal['count', 'last_seen']

CLEAREST: Final = (
    "CASE WHEN bx.text_source = 'human' THEN 3 WHEN bx.text_choice = 'readers_agree' THEN 2 "
    "WHEN bx.text_tier = 'confident' THEN 1 ELSE 0 END"
)
"""How clear a reading is: a person's own text, then both readers agreeing, then a confident tier."""

_ORDER: Final = {
    'count': (
        'c.n DESC, c.vehicle ASC',
        'c.n < :after_value OR (c.n = :after_value AND c.vehicle > :after_vehicle)',
    ),
    'last_seen': (
        'c.last_key DESC, c.vehicle ASC',
        'c.last_key < :after_value OR (c.last_key = :after_value AND c.vehicle > :after_vehicle)',
    ),
}


def vehicles_sql(where: Sequence[str], text_test: str | None, sort: Sort, *, after: bool) -> str:
    """The vehicles of the photos ``where`` keeps, at most ``:lim``, in the order ``sort`` names; ``text_test``
    narrows the boxes to the plate texts asked for (a conjunct over ``bx``); ``after`` adds the keyset after
    ``:after_value`` and ``:after_vehicle``."""
    order, keyset = _ORDER[sort]
    narrowed = '' if text_test is None else f' AND {text_test}'
    resume = f'WHERE {keyset} ' if after else ''
    return (
        'WITH c AS ('  # nosec B608  constant fragments; values are bound
        'SELECT bx.text_fold AS vehicle, count(DISTINCT s.photo_key) AS n, min(s.taken_local) AS first_seen, '
        "max(s.taken_local) AS last_seen, coalesce(max(s.taken_local), TIMESTAMP '0001-01-01') AS last_key, "
        f'(array_agg(s.photo_key ORDER BY {CLEAREST} DESC, s.photo_key DESC))[1] AS cover_key, '
        f'(array_agg(bx.text ORDER BY {CLEAREST} DESC, s.photo_key DESC))[1] AS shown '
        'FROM photo_state s JOIN items i ON i.photo_key = s.photo_key AND i.project_id = s.project_id '
        'JOIN box_state bx ON bx.item_key = i.item_key AND bx.project_id = s.project_id '
        f"WHERE {' AND '.join(where)} AND bx.state <> 'rejected' AND bx.text_fold IS NOT NULL{narrowed} "
        'GROUP BY bx.text_fold) '
        'SELECT c.vehicle, c.n, c.first_seen, c.last_seen, c.last_key, c.shown, c.cover_key, p.image_id AS cover_image_id, p.content_sha256, p.imohash '
        f'FROM c JOIN photos p ON p.photo_key = c.cover_key {resume}ORDER BY {order} LIMIT :lim'
    )


async def vehicles(
    session: AsyncSession,
    where: Sequence[str],
    params: Mapping[str, Any],
    text_test: str | None,
    sort: Sort,
    *,
    after: tuple[Any, str] | None,
    limit: int,
) -> list[Mapping[str, Any]]:
    """Up to ``limit`` vehicles after ``after`` (``(the sort's value, the plate text)`` of the last row)."""
    values: dict[str, Any] = {**params, 'lim': limit}
    if after is not None:
        values.update(after_value=after[0], after_vehicle=after[1])
    rows = await session.execute(
        text(vehicles_sql(where, text_test, sort, after=after is not None)), values
    )
    return [dict(r) for r in rows.mappings()]


READINGS_OF_VEHICLE_SQL = text(
    'SELECT i.photo_key, i.crop_id, b.box_id, b.bbox, b.text, b.text_tier, b.text_source, '  # nosec B608  constant fragments
    'b.text_choice, b.text_disagreement, b.text_reader, '
    '(SELECT jsonb_object_agg(t.reader, t.text) FROM box_texts t WHERE t.box_key = b.box_key '
    "AND t.project_id = :project AND t.reader IN ('line_reader', 'ocr') AND t.text IS NOT NULL) "
    'AS texts FROM items i JOIN box_state b ON b.item_key = i.item_key '
    'WHERE i.photo_key = ANY(:keys) AND i.project_id = :project AND b.project_id = :project '
    "AND b.state <> 'rejected' AND b.text_fold = :vehicle "
    'ORDER BY i.photo_key, i.item_key, b.ordinal'
)


async def readings_of(
    session: AsyncSession, project: Any, photo_keys: Sequence[int], vehicle: str
) -> list[Mapping[str, Any]]:
    """The readings of the vehicle's plate in the given photos (a page of at most 500), in one statement."""
    if not photo_keys:
        return []
    found = await session.execute(
        READINGS_OF_VEHICLE_SQL, {'keys': list(photo_keys), 'project': project, 'vehicle': vehicle}
    )
    return [dict(r) for r in found.mappings()]
