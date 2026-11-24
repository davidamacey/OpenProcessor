"""The one-text groups of text on an object: the folded texts of the readings a library keeps, in
folded-text order, read by keyset on ``ix_box_state_text (project_id, text_fold)``.

Every function takes a session already inside ``project_tx`` and never commits. A group is one
folded text; it counts the items that carry it. Only readings of the tiers in ``GROUP_TIERS`` are
grouped. A box a person drew has no machine reading and so no tier or detection time: it is not a
member of any group.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from sqlalchemy import ARRAY, Integer, Text, bindparam, text


if TYPE_CHECKING:
    import datetime as dt
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

GROUP_TIERS: Final = ('partial', 'confident')
"""The tiers a group holds: `partial` is the best tier a deployment ships today."""

TOTAL_CAP: Final = 10_000
"""The most groups a total counts; the count reads one more to say there are more."""

_PAGE = text(
    'SELECT b.text_fold, count(DISTINCT b.item_key) AS n_items, '
    'min(b.detected_at) AS first_at, max(b.detected_at) AS last_at '
    'FROM box_state b WHERE b.project_id = :project AND b.text_fold IS NOT NULL '
    'AND b.text_tier = ANY(:tiers) AND b.detected_at IS NOT NULL '
    'AND (CAST(:after AS text) IS NULL OR b.text_fold > :after) '
    'GROUP BY b.text_fold ORDER BY b.text_fold LIMIT :limit'
).bindparams(bindparam('tiers', type_=ARRAY(Text())))

_COUNT = text(
    'SELECT count(*) FROM (SELECT 1 FROM box_state b WHERE b.project_id = :project '
    'AND b.text_fold IS NOT NULL AND b.text_tier = ANY(:tiers) AND b.detected_at IS NOT NULL '
    'GROUP BY b.text_fold LIMIT :cap) g'
).bindparams(bindparam('tiers', type_=ARRAY(Text())), bindparam('cap', type_=Integer()))

_REPRESENTATIVES = text(
    'SELECT DISTINCT ON (b.text_fold) b.text_fold, i.crop_id, b.box_id, b.bbox '
    'FROM box_state b JOIN items i ON i.item_key = b.item_key '
    'WHERE b.project_id = :project AND b.text_fold = ANY(:folds) AND b.text_tier = ANY(:tiers) '
    'AND b.detected_at IS NOT NULL '
    'ORDER BY b.text_fold, (b.text_tier = :best) DESC, b.score DESC NULLS LAST, '
    'b.item_key, b.box_id'
).bindparams(bindparam('folds', type_=ARRAY(Text())), bindparam('tiers', type_=ARRAY(Text())))


@dataclass(frozen=True)
class GroupRow:
    text_fold: str
    n_items: int
    first_at: dt.datetime
    last_at: dt.datetime


@dataclass(frozen=True)
class RepresentativeRow:
    """The box that stands for a group: its best-tier, best-scored box."""

    text_fold: str
    crop_id: uuid.UUID
    box_id: str
    bbox: list[float]


async def group_rows(
    session: AsyncSession, project_id: uuid.UUID, after: str | None, limit: int
) -> list[GroupRow]:
    """Up to ``limit`` groups whose folded text sorts after ``after``, in folded-text order."""
    rows = await session.execute(
        _PAGE,
        {'project': project_id, 'tiers': list(GROUP_TIERS), 'after': after, 'limit': limit},
    )
    return [GroupRow(r.text_fold, r.n_items, r.first_at, r.last_at) for r in rows]


async def group_total(session: AsyncSession, project_id: uuid.UUID) -> tuple[int, bool]:
    """``(groups, capped)``: the groups of the project up to :data:`TOTAL_CAP`, and whether there
    are more."""
    n = (
        await session.execute(
            _COUNT, {'project': project_id, 'tiers': list(GROUP_TIERS), 'cap': TOTAL_CAP + 1}
        )
    ).scalar_one()
    return min(n, TOTAL_CAP), n > TOTAL_CAP


async def representatives(
    session: AsyncSession, project_id: uuid.UUID, folds: list[str]
) -> dict[str, RepresentativeRow]:
    """The representative box of each of ``folds``, by one statement for the page."""
    if not folds:
        return {}
    rows = await session.execute(
        _REPRESENTATIVES,
        {
            'project': project_id,
            'folds': folds,
            'tiers': list(GROUP_TIERS),
            'best': GROUP_TIERS[-1],
        },
    )
    return {
        r.text_fold: RepresentativeRow(r.text_fold, r.crop_id, r.box_id, list(r.bbox)) for r in rows
    }
