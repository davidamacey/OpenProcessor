"""What a print document's newest output is worth at the moment it is read: whether the document lost a photo
since the file was made, and how far a running export is. Both are read, never stored, so the output the
document carries (``PrintDocument.output``) and the output routes say the same.

Every function takes a session already inside the project's transaction. ``rules`` is the memories engine's
eligibility, read by the caller outside a transaction.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from src.db.repos import jobs as jobs_repo
from src.services.library.prints import stale


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos import print_documents, print_outputs
    from src.services.library.memories.eligibility import Eligibility


def holds_file(output: print_outputs.OutputRow) -> bool:
    """Whether the output is done and its file is still stored: the only kind that can read stale."""
    return output.status == 'done' and output.file_deleted_at is None


async def output_is_stale(
    session: AsyncSession,
    project: uuid.UUID,
    rules: Eligibility,
    print_key: int,
    n_photos: int,
    output: print_outputs.OutputRow,
) -> bool:
    """Whether a done output that still has its file belongs to a document that lost a photo or holds one the
    rules no longer allow."""
    if not holds_file(output):
        return False
    return bool(
        await stale.stale_print_keys(session, project, rules, [stale.Held(print_key, n_photos)])
    )


async def stale_cards(
    session: AsyncSession,
    project: uuid.UUID,
    rules: Eligibility,
    cards: Sequence[print_documents.CardRow],
) -> set[int]:
    """The ``print_key`` of each listed document whose newest output reads stale: the rule of
    :func:`output_is_stale` for a whole page, in two reads."""
    held = [
        stale.Held(c.print_key, c.n_photos)
        for c in cards
        if c.output_status == 'done' and c.output_file_deleted_at is None
    ]
    return await stale.stale_print_keys(session, project, rules, held) if held else set()


async def output_progress(
    session: AsyncSession, project: uuid.UUID, output: print_outputs.OutputRow
) -> float:
    """``0.0`` to ``1.0``: a done output is whole, a running one reads its job's counters, any other has none."""
    if output.status == 'done':
        return 1.0
    if output.status != 'running' or output.job_id is None:
        return 0.0
    job_id = output.job_id
    row = await session.run_sync(lambda sync: jobs_repo.get(sync, job_id, project))
    seen = (row.progress or {}) if row is not None else {}
    total = seen.get('total')
    return min(1.0, seen.get('done', 0) / total) if total else 0.0
