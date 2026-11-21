"""Pipeline health snapshot for the auto-label run.

* :func:`pipeline_health_snapshot`: the counts the labeler dashboard cares about (total, validated,
  unvalidated, has_class, unembedded), read from the record's summaries and one grouped read of the
  primary item space.

Used by the auto-label run to render the ``baseline`` and ``after`` blocks of its result so the
labeler can show a real before/after delta.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.project_context import current_project_id
from src.db.repos import embedding_spaces, vector_state_counts
from src.db.repos.class_counts import class_count_rows
from src.db.repos.project_counts import project_totals
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import Target


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


async def _unembedded(session: AsyncSession, project: uuid.UUID, items: int) -> int:
    """Items with no vector in the primary item space (not in the working set: the VLM, clustering
    and search skip them); every item when the project has no primary item space yet."""
    space = await embedding_spaces.get_primary_space(session, project, Target.ITEM)
    if space is None:
        return items
    counts = await vector_state_counts.count_by_state(
        session, project, table=space.vector_table, space_id=space.id, where=None
    )
    return counts.not_selected + counts.deferred + counts.failed


async def pipeline_health_snapshot() -> dict[str, int]:
    """The counts of the bound project in one short session: totals and validated from the item
    summary, ``has_class`` from the per-class summary, ``unembedded`` from the vector state."""
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        totals = (await project_totals(session, [project]))[project]
        classes = await class_count_rows(session, project)
        unembedded = await _unembedded(session, project, totals.items)
    return {
        'total_crops': totals.items,
        'validated': totals.validated,
        'unvalidated': totals.items - totals.validated,
        'has_class': sum(c.total for c in classes),
        'unembedded': unembedded,
    }
