"""The two passes of the exclusive group ``region_text_write`` hand over to each other: when the photo plate pass
(``library_plates``) or the video follow-up pass (``library_video_objects``) ends and the other has work waiting, the
other is started.

A pass cannot start the other from inside its own run: both are in one exclusive group, so while the first holds it the
start answers ``job_busy`` and nothing would ever start the second. The start is made after the first job's row is
final and the group is free, by the task wrapper (``register_job(..., after_end=...)``, which calls :func:`after_pass`
once the terminal state is written). Only a pass that completed hands over: a cancelled, paused, failed or interrupted
one leaves its work on the ledger, and the next trigger (an analysis or a photo run that ends, the plate switch turning
back on) starts the pass that is wanted.

A start that finds the group busy again (a purge, a re-read or a vote began meanwhile) is not an error: the job in the
group, or the trigger after it, finds the same work, because the work list of each pass is the analysis ledger.
Counts only in the log; no reading is logged.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Final

from sqlalchemy.exc import SQLAlchemyError

from src.config.project_context import bind_project
from src.core.exceptions import RequestRejectedError
from src.core.logging import get_logger
from src.db.engine import run_with_tick_engine
from src.db.session import system_actor
from src.domain import job_states as js
from src.services.library import plate_job
from src.services.library.video import objects_job
from src.services.periodic.runner import start_job_or_busy
from src.services.projects.registry import get_project_registry


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from src.tasks.runtime.job_task import Ended

logger = get_logger(__name__)

REQUESTER: Final = 'region-pass-chain'
FINISHED_WELL: Final = frozenset({js.COMPLETED, js.COMPLETED_WITH_ERRORS})
SUCCESSOR: Final[dict[str, tuple[str, Callable[[uuid.UUID], Awaitable[bool]]]]] = {
    plate_job.JOB_KIND: (objects_job.JOB_KIND, objects_job.wants_run),
    objects_job.JOB_KIND: (plate_job.JOB_KIND, plate_job.wants_run),
}
"""The pass that follows each pass, and the test that it has work waiting."""


def key_of(kind: str, ended_job: uuid.UUID) -> str:
    """The idempotency key of the start after the job ``ended_job``: a redelivery of its message starts one."""
    return f'{kind}:after:{ended_job}'


async def start_successor(project: uuid.UUID, kind: str, job_id: uuid.UUID) -> str | None:
    """Start the pass that follows the finished job ``job_id`` of ``kind`` when it has work waiting; the kind started,
    or ``None`` (nothing waits, or the group is busy again)."""
    successor = SUCCESSOR.get(kind)
    if successor is None:
        return None
    next_kind, wants_run = successor
    if not await wants_run(project):
        return None
    started = await start_job_or_busy(
        project,
        next_kind,
        key_of(next_kind, job_id),
        requested_by=REQUESTER,
        parent_job_id=job_id,
    )
    return next_kind if started else None


async def _after(ended: Ended) -> None:
    assert ended.project_id is not None  # a project-scoped kind
    assert ended.project_slug is not None
    registry = get_project_registry()
    await registry.ensure_fresh()
    record = registry.get(ended.project_slug)
    if record is None:
        logger.warning('region_chain_project_gone', job_id=str(ended.job_id))
        return
    with bind_project(record), system_actor('region pass chain'):
        started = await start_successor(ended.project_id, ended.kind, ended.job_id)
    if started is not None:
        logger.info('region_chain_started', job=started, after=str(ended.job_id))


def after_pass(ended: Ended) -> None:
    """The task wrapper's hook, called once the job's terminal state is written: hand over to the other pass of the
    group when this one completed and the other has work waiting. A failed start does not undo the finished pass."""
    if ended.status not in FINISHED_WELL or ended.project_id is None:
        return
    try:
        asyncio.run(run_with_tick_engine(_after(ended), 'op-region-chain'))
    except (RequestRejectedError, SQLAlchemyError, OSError) as exc:
        logger.warning(
            'region_chain_not_started', job_id=str(ended.job_id), kind=ended.kind, error=str(exc)
        )
