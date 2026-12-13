"""The grouped reads of ``jobs`` behind the queue gauges (``op.periodic.job_stats``).

The functions take the caller's session inside a deployment transaction and never commit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import text

from src.domain import job_states as js


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

STATUSES = (js.QUEUED, js.RUNNING, js.PAUSED, js.INTERRUPTED)

# The statuses are written into the text (constants of ``job_states``), not bound: the statements must imply
# the predicate of ``ix_jobs_open`` (kind, status, with queued_at carried, where the status is one of
# these), which the planner can prove only from constants. The counts are an index-only scan of the open rows;
# the oldest queued job reads ``ix_jobs_queued`` (``queued_at`` where the status is 'queued'), the queued rows only.
_OPEN = ', '.join(f"'{status}'" for status in STATUSES)
_COUNTS = text(
    f'SELECT kind, status, count(*) AS n FROM jobs WHERE status IN ({_OPEN}) GROUP BY kind, status'  # nosec B608  constants of job_states
)
_OLDEST = text(
    'SELECT kind, extract(epoch FROM now() - min(queued_at)) AS age FROM jobs '
    "WHERE status = 'queued' GROUP BY kind"
)
# ``ix_jobs_finished_at``: the last day's finished rows, then the status test
_FAILED = text(
    'SELECT kind, count(*) AS n FROM jobs '
    "WHERE status = 'failed' AND finished_at > now() - interval '24 hours' GROUP BY kind"
)


async def read_job_gauges(
    session: AsyncSession,
) -> tuple[dict[tuple[str, str], int], dict[str, float], dict[str, int]]:
    """``(open jobs by (kind, status), oldest queued age by kind, failed in 24 h by kind)``."""
    counts = {(r.kind, r.status): int(r.n) for r in (await session.execute(_COUNTS))}
    oldest = {r.kind: float(r.age) for r in (await session.execute(_OLDEST))}
    failed = {r.kind: int(r.n) for r in (await session.execute(_FAILED))}
    return counts, oldest, failed
