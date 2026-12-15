"""Fills the snapshot gauges of :mod:`src.services.curation.ops_metrics`.

Queue depth describes state that lives in the database, not events a code path emits, so the
API samples it on a timer. Every uvicorn worker runs the loop; a stamp file in the
multiprocess directory lets one of them per interval do the database work (the gauges are
``livemostrecent``, so whichever process wrote last is what a scrape shows). A failed read
leaves the previous value in place -- never a made-up zero.

Queue mapping (what each ``queue`` label means in this codebase), read from the summaries of
every active project in one statement per summary (:func:`project_totals`):

* ``segment`` -- items awaiting region detection (``pending_detection``).
* ``label`` -- items awaiting VLM verification (``pending_verification``).
* ``ingest`` -- not emitted: ingest is a synchronous request, nothing is persisted
  as waiting.
"""

from __future__ import annotations

import asyncio
import contextlib
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

from sqlalchemy.exc import SQLAlchemyError

from src.config.database import DatabaseConfigError
from src.config.env import env_float, env_optional_str
from src.core.logging import get_logger
from src.db.repos.project_counts import project_totals
from src.db.session import async_session_factory, deployment_tx
from src.services.curation.ops_metrics import (
    OP_QUEUE_DEPTH,
    OP_WORKER_LAST_HEARTBEAT_TIMESTAMP_SECONDS,
    OP_WORKER_UP,
    OTHER_PROJECT,
    allowed_project_slugs,
)


if TYPE_CHECKING:
    from collections.abc import Iterable

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.config.projects import ProjectRecord


logger = get_logger(__name__)

DEFAULT_INTERVAL_S = 30.0


async def refresh_queues(session: AsyncSession, records: Iterable[ProjectRecord]) -> None:
    """Set the queue depth gauges for ``records``, one project label each."""
    named = {r.id: r.slug for r in records if r.id is not None}
    allowed = allowed_project_slugs(named.values())
    try:
        async with deployment_tx(session, 'ops metrics queue depth'):
            totals = await project_totals(session, list(named))
    except (SQLAlchemyError, DatabaseConfigError) as exc:
        logger.warning('ops_metrics_queue_snapshot_failed', error=str(exc))
        return
    depth: dict[tuple[str, str], int] = defaultdict(int)
    for project_id, slug in named.items():
        label = slug if slug in allowed else OTHER_PROJECT
        depth['segment', label] += totals[project_id].pending_detection
        depth['label', label] += totals[project_id].pending_verification
    for (queue, project), n in depth.items():
        OP_QUEUE_DEPTH.labels(queue=queue, project=project).set(n)


async def refresh_segmenter_up(*, now: float) -> None:
    """Probe the segmenter's ``/health``: ``op_worker_up{worker="segmenter"}``."""
    from src.services.detection.segmenter_http import first_segmenter_url, segmenter_instances

    url = first_segmenter_url()
    if not url:
        return
    up = await segmenter_instances(url) is not None
    OP_WORKER_UP.labels(worker='segmenter').set(1 if up else 0)
    if up:
        OP_WORKER_LAST_HEARTBEAT_TIMESTAMP_SECONDS.labels(worker='segmenter').set(now)


async def refresh_once(session: AsyncSession, records: Iterable[ProjectRecord]) -> None:
    await refresh_queues(session, records)
    await refresh_segmenter_up(now=time.time())


def refresh_interval_s() -> float:
    return env_float('OP_METRICS_REFRESH_INTERVAL_S', DEFAULT_INTERVAL_S, minimum=0.0)


def _claim_turn(interval_s: float) -> bool:
    """True when this process should refresh now: no other API worker did within
    the interval. Best effort -- a race only means two refreshes, never none."""
    directory = env_optional_str('PROMETHEUS_MULTIPROC_DIR')
    if not directory:
        return True
    stamp = Path(directory) / 'ops_metrics_refresh.stamp'
    try:
        if time.time() - stamp.stat().st_mtime < interval_s * 0.8:
            return False
    except FileNotFoundError:
        pass
    except OSError:
        return True
    with contextlib.suppress(OSError):
        stamp.touch()
    return True


async def refresh_loop() -> None:
    """Long-lived API task; one failing tick never kills it."""
    from src.services.projects.registry import get_project_registry

    interval = refresh_interval_s()
    if interval <= 0:
        return
    await asyncio.sleep(random.uniform(0, interval))
    while True:
        try:
            if _claim_turn(interval):
                registry = get_project_registry()
                await registry.ensure_fresh()
                async with async_session_factory()() as session:
                    await refresh_once(session, registry.active_projects())
        except Exception as exc:
            logger.warning('ops_metrics_refresh_failed', error=str(exc), exc_info=True)
        await asyncio.sleep(interval)
