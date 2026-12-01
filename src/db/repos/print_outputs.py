"""What the print sweep needs beyond ``print_documents``: a document's photo count and its newest done output.

Every function takes a session already inside a project transaction and never commits.

* ``SWEEP_FACTS_SQL``: the primary key of ``print_documents`` for the documents of one page of the sweep's
  walk, and for each the newest done output through ``ix_print_outputs_document`` (``print_key``,
  ``output_key DESC``). One statement for the whole page, never one per output.
* ``TITLE_SQL``: the primary key of ``print_documents``; the title a download is named from.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import text


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class SweepFacts:
    """A document as the sweep judges its outputs: how many photos it was made of, and which output is
    its newest done one (``None`` while it has none)."""

    n_photos: int
    newest_done: int | None


SWEEP_FACTS_SQL = text(
    'SELECT d.print_key, d.n_photos, ('
    'SELECT max(o.output_key) FROM print_outputs o '
    "WHERE o.print_key = d.print_key AND o.status = 'done') AS newest_done "
    'FROM print_documents d '
    'WHERE d.project_id = :project AND d.print_key = ANY(CAST(:keys AS bigint[]))'
)


async def sweep_facts(
    session: AsyncSession, project: uuid.UUID, print_keys: Sequence[int]
) -> dict[int, SweepFacts]:
    """``print_key -> facts`` of the documents (a key with no document is absent)."""
    if not print_keys:
        return {}
    rows = await session.execute(
        SWEEP_FACTS_SQL, {'project': project, 'keys': sorted(set(print_keys))}
    )
    return {r.print_key: SweepFacts(r.n_photos, r.newest_done) for r in rows}


TITLE_SQL = text(
    'SELECT title FROM print_documents WHERE project_id = :project AND print_key = :key'
)


async def title_of(session: AsyncSession, project: uuid.UUID, print_key: int) -> str:
    """The document's title (an empty string for a document that is gone)."""
    row = (await session.execute(TITLE_SQL, {'project': project, 'key': print_key})).one_or_none()
    return '' if row is None else str(row.title)
