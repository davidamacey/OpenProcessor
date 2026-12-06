"""What a combine writes that no other writer owns: the counters of the items it copies.

A copied item keeps its source's ``box_seq``, ``geometry_seq`` and ``region_seq`` so the box rows and
claims copied with it (which carry the source's ``region_seq``) stay current and a box id is never
minted twice. Runs inside the caller's ``project_tx``; never commits. One statement per call,
by item key (``items`` primary key).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, Integer, bindparam, text

from src.db.rowcount import rows_affected


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

_COUNTERS = text(
    """
    UPDATE items SET box_seq = v.box_seq, geometry_seq = v.geometry_seq, region_seq = v.region_seq
    FROM unnest(:keys, :box, :geometry, :region) AS v(item_key, box_seq, geometry_seq, region_seq)
    WHERE items.item_key = v.item_key
    """
).bindparams(
    bindparam('keys', type_=ARRAY(BigInteger())),
    bindparam('box', type_=ARRAY(Integer())),
    bindparam('geometry', type_=ARRAY(Integer())),
    bindparam('region', type_=ARRAY(Integer())),
)


async def copy_item_counters(
    session: AsyncSession, rows: Sequence[tuple[int, int, int, int]]
) -> int:
    """Set ``(item_key, box_seq, geometry_seq, region_seq)`` of each row on the target items; the
    number of items updated."""
    if not rows:
        return 0
    result = await session.execute(
        _COUNTERS,
        {
            'keys': [r[0] for r in rows],
            'box': [r[1] for r in rows],
            'geometry': [r[2] for r in rows],
            'region': [r[3] for r in rows],
        },
    )
    return rows_affected(result)


__all__ = ['copy_item_counters']
