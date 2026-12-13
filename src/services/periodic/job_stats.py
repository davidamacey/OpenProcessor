"""``op.periodic.job_stats``: queue and job gauges from the database, the truth, not the broker.

One grouped read over ``jobs`` sets ``op_jobs{kind,status}`` (queued, running, paused,
interrupted), ``op_jobs_oldest_queued_seconds{kind}`` and ``op_jobs_failed_24h{kind}`` for every
registered job kind, zero where there is none, so a dashboard never sees a missing series. The
gauges use ``livemostrecent``: each beat tick runs in some pool child, and the most recent value of
a live process wins (https://prometheus.github.io/client_python/multiprocess/).
"""

from __future__ import annotations

from prometheus_client import Gauge

from src.config.job_kinds import KINDS
from src.db.repos.job_stats_reads import STATUSES, read_job_gauges
from src.db.session import async_session_factory, deployment_tx
from src.domain import job_states as js


OP_JOBS = Gauge(
    'op_jobs',
    'Jobs by kind and status (queued, running, paused, interrupted).',
    ('kind', 'status'),
    multiprocess_mode='livemostrecent',
)
OP_JOBS_OLDEST_QUEUED_SECONDS = Gauge(
    'op_jobs_oldest_queued_seconds',
    'Age of the oldest queued job of each kind.',
    ('kind',),
    multiprocess_mode='livemostrecent',
)
OP_JOBS_FAILED_24H = Gauge(
    'op_jobs_failed_24h',
    'Jobs of each kind that failed in the last 24 hours.',
    ('kind',),
    multiprocess_mode='livemostrecent',
)


async def tick() -> dict[str, int]:
    """Read the three groupings in one transaction and set every gauge; the queued total."""
    async with async_session_factory()() as session, deployment_tx(session, 'job gauges'):
        counts, oldest, failed = await read_job_gauges(session)
    kinds = set(KINDS) | {kind for kind, _ in counts} | set(oldest) | set(failed)
    for kind in kinds:
        for status in STATUSES:
            OP_JOBS.labels(kind, status).set(counts.get((kind, status), 0))
        OP_JOBS_OLDEST_QUEUED_SECONDS.labels(kind).set(oldest.get(kind, 0.0))
        OP_JOBS_FAILED_24H.labels(kind).set(failed.get(kind, 0))
    return {'queued': sum(n for (_, status), n in counts.items() if status == js.QUEUED)}
