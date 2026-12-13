"""The erasure runner's step 7: the plate-text tables of a project, emptied a chunk at a time.

Like :mod:`src.db.repos.erasure`, the function takes the caller's session and runs in the guard of the
project's ``erasure_jobs`` row.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import column, delete, select, table, text

from src.db.rowcount import rows_affected


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


# The project's ``region`` still boxes (a plate found inside a vehicle's box; only a region box has a parent), by the
# partial index ``ix_video_still_boxes_parent``; their readings go by cascade.
DELETE_REGION_BOXES = text(
    'DELETE FROM video_still_boxes WHERE still_box_key IN (SELECT still_box_key FROM video_still_boxes '  # nosec B608
    'WHERE parent_still_box_key IS NOT NULL AND project_id = :project LIMIT :limit)'
)


async def delete_region_boxes_chunk(
    session: AsyncSession, project_id: uuid.UUID, limit: int
) -> int:
    """Delete up to ``limit`` of the project's ``region`` still boxes (their readings by cascade); how many went."""
    result = await session.execute(DELETE_REGION_BOXES, {'project': project_id, 'limit': limit})
    return rows_affected(result)


async def delete_text_chunk(
    session: AsyncSession, project_id: uuid.UUID, table_name: str, key_column: str, limit: int
) -> int:
    """Delete the first ``limit`` rows of the project in a listed plate-text table, in key order
    (the table's index on ``(project_id, key)``, which the listing chapter adds with the table); the
    rows deleted. The names come from ``catalogue.PLATE_TEXT_TABLES``, never from a caller."""
    t = table(table_name, column('project_id'), column(key_column))
    first = (
        select(t.c[key_column])
        .where(t.c.project_id == project_id)
        .order_by(t.c[key_column])
        .limit(limit)
    )
    # the project again on the delete: a key such as a plate's text is the project's own, so another project's row
    # may carry the same one
    result = await session.execute(
        delete(t).where(t.c.project_id == project_id, t.c[key_column].in_(first.scalar_subquery()))
    )
    return rows_affected(result)
