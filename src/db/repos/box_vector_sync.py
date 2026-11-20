"""Keep box vectors in step with a person's edit: which boxes still need one, and which have lost theirs.

A box vector is stored against the region revision of its item (``input_rev``,
:func:`src.db.repos.vectors.replace_box_vectors`), so a box has a current vector when its row in the
space's table carries the item's present revision. Only boxes that have a ``box_key`` can have one:
a box that exists only through a claim has no identity row to key a vector on (15a section 4.4).

One statement each, inside the caller's ``project_tx``. ``box_state`` is read through
``uq_box_state_item_box`` (its leading column is ``item_key``), ``item_state`` and the vector table
through their primary keys; the delete reaches a box by item through ``uq_region_boxes_item_box``,
its ``box_state`` row by ``ix_box_state_box_key`` and its vector by the table's primary key.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import text

from src.db.repos.reindex_reads import EMBEDDED_BOX_STATES
from src.db.vector_ddl import qualified_of


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.vector_ddl import SpaceName


def boxes_without_current_vector_sql(table: str) -> str:
    """The embeddable keyed boxes of ``:items`` that have no vector at their item's revision."""
    return (
        'SELECT bs.box_key AS box_key FROM box_state bs '  # nosec B608  table validated by qualified_of()
        'JOIN item_state s ON s.item_key = bs.item_key '
        'WHERE bs.project_id = :project AND bs.item_key = ANY(CAST(:items AS bigint[])) '
        'AND bs.box_key IS NOT NULL AND bs.state = ANY(CAST(:states AS text[])) '
        f'AND NOT EXISTS (SELECT 1 FROM {table} v WHERE v.subject_key = bs.box_key '
        'AND v.input_rev = s.region_revision) ORDER BY bs.box_key'
    )


async def boxes_without_current_vector(
    session: AsyncSession,
    project_id: uuid.UUID,
    lock_key: int,
    space: SpaceName,
    item_keys: Iterable[int],
) -> list[int]:
    """The ``box_key`` of each embeddable box of the items with no vector for its item's revision."""
    items = sorted(set(item_keys))
    if not items:
        return []
    rows = await session.execute(
        text(boxes_without_current_vector_sql(qualified_of(lock_key, space))),
        {'project': project_id, 'items': items, 'states': list(EMBEDDED_BOX_STATES)},
    )
    return [int(r.box_key) for r in rows]


def drop_vectors_of_dropped_boxes_sql(table: str) -> str:
    """Delete the vectors of the boxes of ``:items`` that no longer have an embeddable ``box_state`` row."""
    return (
        f'DELETE FROM {table} AS v USING region_boxes AS b '  # nosec B608  table validated by qualified_of()
        'WHERE v.subject_key = b.box_key AND b.item_key = ANY(CAST(:items AS bigint[])) '
        'AND NOT EXISTS (SELECT 1 FROM box_state bs WHERE bs.box_key = b.box_key '
        'AND bs.state = ANY(CAST(:states AS text[])))'
    )


async def drop_vectors_of_dropped_boxes(
    session: AsyncSession, lock_key: int, space: SpaceName, item_keys: Iterable[int]
) -> int:
    """Delete the vector of each box of the items a person deleted or turned to a state that carries
    none (rejected, proposed); the rows deleted. Run under the items' locks, after the claims."""
    items = sorted(set(item_keys))
    if not items:
        return 0
    result = await session.execute(
        text(drop_vectors_of_dropped_boxes_sql(qualified_of(lock_key, space))),
        {'items': items, 'states': list(EMBEDDED_BOX_STATES)},
    )
    return int(result.rowcount)  # type: ignore[attr-defined]  # a DML result
