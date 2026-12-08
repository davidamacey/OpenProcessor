"""Per-field coverage for ``GET /curation/methods`` and the review queues, read from the record.

``field_coverage`` is ``0`` when no item of the project carries the field and ``None`` otherwise ("some
items carry it, or the record does not count it"): the frontend reads only "is it a confirmed zero"
(``hasFieldCoverage``), and an exact per-field count would read every item of the project on each
request. ``field_coverage_total`` is the exact item total, from the summary. Nothing is cached: each
answer is one statement bounded by the indexes of :mod:`src.db.repos.field_presence`, so two API workers
never disagree.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.repos.embedding_spaces import get_primary_space
from src.db.repos.field_presence import fields_present
from src.db.repos.reindex_reads import count_subjects
from src.db.session import project_tx
from src.domain.embedding_spaces import Target
from src.services.clustering.assign import serving_partition_id
from src.services.curation.workflow_steps import ITEM_LEVEL


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


async def field_coverage(
    session: AsyncSession, project_id: uuid.UUID, fields: frozenset[str]
) -> dict[str, int | None]:
    """``{field: 0 | None}`` for each asked field: ``0`` where the record shows no item of the project
    carrying it, ``None`` where one does or the record does not count it."""
    if not fields:
        return {}
    async with project_tx(session, project_id):
        space = await get_primary_space(session, project_id, Target.ITEM)
        partition = await serving_partition_id(
            session, project=project_id, target=Target.ITEM.value, level=ITEM_LEVEL
        )
        present = await fields_present(
            session,
            project_id,
            fields,
            partition_id=partition,
            vector_field=None if space is None else space.vector_field,
            vector_table=None if space is None else space.vector_table,
        )
    return {field: 0 if present[field] is False else None for field in fields}


async def coverage_total(session: AsyncSession, project_id: uuid.UUID) -> int:
    """The project's item total (the pool a coverage is a share of)."""
    async with project_tx(session, project_id):
        return await count_subjects(session, project_id, Target.ITEM)
