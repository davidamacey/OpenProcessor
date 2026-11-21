"""The ``segment`` action: re-queue the run's items for the region worker, wait for it.

The worker is a separate process. The run stamps each item it re-queues with how the worker
verifies the new boxes (``region_run_verify``, cleared by the worker when it writes the item), then
sits in ``waiting_region`` until no item of the run is pending (the region status of its items, read
from the record in one statement per poll). A validated set is never re-queued (the lock rule), so
it is not waited for.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from src.config import RegionStatus
from src.config.project_context import current_project_id
from src.db.repos.items import item_keys_by_crop_id
from src.db.repos.region_results import current_statuses
from src.db.session import async_session_factory, project_tx
from src.services.curation.assist.models import SegmentResult
from src.services.curation.region_requeue import apply_requeue_ids


if TYPE_CHECKING:
    from opensearchpy import AsyncOpenSearch

    from src.tasks.runtime.context import JobContext

POLL_S = 2.0
WAIT_MAX_S = 2.5 * 3600.0
"""A region worker that never answers must not hold the run forever; shorter than the kind's
3 h soft limit, so the run ends with ``pending`` reported and time left for the VLM stage."""
_PAGE = 500


async def requeue_for_run(
    opensearch: AsyncOpenSearch, ids: list[str], *, run_id: str, verify: str
) -> int:
    """Re-queue ``ids`` for detection with ``run_id`` and ``verify`` stamped on them;
    how many were queued."""
    queued = 0
    for start in range(0, len(ids), _PAGE):
        result = await apply_requeue_ids(
            opensearch,
            ids[start : start + _PAGE],
            target=RegionStatus.PENDING_DETECTION,
            clear_detection=True,
            stamp={'region_run_id': run_id, 'region_run_verify': verify},
        )
        queued += result['updated']
    return queued


async def _item_keys(ids: list[str]) -> list[int]:
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        return list((await item_keys_by_crop_id(session, project, ids)).values())


async def _statuses(keys: list[int]) -> list[str | None]:
    """The stored region status of each of the run's items (``None``: no region result yet), in one
    statement."""
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        return list((await current_statuses(session, keys)).values())


async def wait_for_region(ctx: JobContext, ids: list[str], queued: int) -> SegmentResult:
    """Wait until none of the run's ``ids`` is pending, or the run is cancelled or the wait limit
    passes (the remainder is reported as ``pending``). ``queued`` is how many the run re-queued."""
    pending_statuses = {
        RegionStatus.PENDING_DETECTION.value,
        RegionStatus.PENDING_VERIFICATION.value,
    }
    keys = await _item_keys(ids) if queued else []
    waited = 0.0
    while True:
        statuses = await _statuses(keys) if queued else []
        pending = sum(1 for status in statuses if status in pending_statuses)
        failed = sum(1 for status in statuses if status == RegionStatus.DETECTION_FAILED.value)
        done = max(0, queued - pending)
        await ctx.progress(done, queued, 'waiting_region')
        if pending == 0 or ctx.cancelled() or waited >= WAIT_MAX_S:
            return SegmentResult(queued=queued, done=done - failed, pending=pending, failed=failed)
        await asyncio.sleep(POLL_S)
        waited += POLL_S


__all__ = ['POLL_S', 'WAIT_MAX_S', 'requeue_for_run', 'wait_for_region']
