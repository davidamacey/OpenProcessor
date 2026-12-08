"""Per-queue status served on ``GET /review/tabs``: which queues exist and how many items each holds.

A queue that cannot fill is absent from the list; ``absent_queues`` gives the sentence the next steps
(``workflow_steps``) serve for it. The counts follow the caller's filter and come from the record
(:func:`src.services.curation.review_listing.review_tab_totals`), so the rail needs no request per
queue.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.repos.review_counts import tab_totals
from src.db.session import project_tx


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


NO_AUDIT_SAMPLE = (
    'No audit sample is pending. Draw one to check how often the machine labels are right.'
)


def absent_queues(*, has_pending_audit: bool) -> dict[str, str]:
    """Each queue that cannot hold items in this project right now, with why."""
    return {} if has_pending_audit else {'audit': NO_AUDIT_SAMPLE}


async def has_pending_audit(session: AsyncSession, project_id: uuid.UUID) -> bool:
    """Whether a drawn crop still waits for a human, holdout included (one summary read)."""
    async with project_tx(session, project_id):
        totals = await tab_totals(session, project_id, ['audit'], include_test=True)
    return totals['audit'] > 0
