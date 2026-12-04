"""``op.periodic.embedding_backfill``: fill the holes of the spaces that are not primary.

Ingest writes the primary spaces only, and a refreshed photo's old vectors are deleted in every live frame space
(``docs/design/changed_file_same_photo_plan.md`` section 5), so a ready optional or candidate space falls behind its
library: a photo added or edited since its build has no vector in it. The record of that is the absence of the row,
which is also what a backfill reads (:func:`~src.db.repos.reindex_reads.page_sql`, ``missing_only``). This tick asks
the switch's question for each such space (one key-ordered walk that stops at the first hole), except that a
subject with a ``vector_gaps`` row is left out (:func:`has_hole_to_fill`), and where there is a hole it starts the
same ``embedding_reindex`` backfill job the ``POST .../build`` route starts
(:func:`~src.services.embedding_spaces.start.build_again`).

The job is the singleton of its space (the exclusive scope ``<target>:<space_key>``): a start while one is live answers
``job_busy`` and waits for the next tick, and the idempotency key carries the time slot, so a message delivered twice
starts one job. A space that is not ready (building, failed, retiring) is left to the job that owns it.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from src.config.advisory_locks import EMBEDDING_BACKFILL
from src.core.exceptions import RequestRejectedError
from src.core.logging import get_logger
from src.db.repos import reindex_reads as reads
from src.db.repos.embedding_spaces import list_spaces
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import Role, Status, Target
from src.services.embedding_spaces import start
from src.services.embedding_spaces.capacity import RecordCapacity
from src.services.embedding_spaces.dependents import is_job_busy
from src.services.embedding_spaces.reindex import ReindexMode
from src.services.periodic.runner import BEAT_REQUESTER, TickProject, TickReport, for_each_project


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.embedding_spaces import SpaceRow

logger = get_logger(__name__)

TASK = 'op.periodic.embedding_backfill'
BACKFILLED_TARGETS = (Target.ITEM, Target.BOX, Target.FRAME)
"""The targets filled from the record: the ones :mod:`~src.db.repos.reindex_reads` walks. A face space is written by
the face analysis and a video-frame space by the video analysis."""
SLOT_S = 60
"""The idempotency slot: a message delivered twice within it starts one job."""
BATCH_SIZE = 64
"""The batch of a backfill job, as the route's default."""


def lagging_candidates(spaces: list[SpaceRow]) -> list[SpaceRow]:
    """The ready spaces a backfill can fill that ingest does not write: every one that is not primary."""
    return [
        s
        for s in spaces
        if s.role is not Role.PRIMARY
        and s.status is Status.READY
        and s.target in BACKFILLED_TARGETS
    ]


async def has_hole_to_fill(session: AsyncSession, project_id: uuid.UUID, space: SpaceRow) -> bool:
    """:func:`~src.services.embedding_spaces.switch.has_missing` without the subjects whose absence is on record: a
    subject with a ``vector_gaps`` row in the space (``not_selected``, or ``failed``) is not tried again by the beat,
    so one that can never be embedded does not start a failing job every tick. An edit of its photo deletes the
    gap, which is the change of input that earns another try. The switch's own read is unchanged: a hole blocks a
    promotion."""
    async with project_tx(session, project_id):
        found = await reads.page_docs(
            session,
            project_id,
            space.target,
            space.vector_table,
            after=0,
            limit=1,
            missing_only=True,
            skip_gapped_in=space.id,
        )
    return bool(found)


async def backfill_project(project_id: uuid.UUID, slot: int) -> list[str]:
    """Start the backfill of each non-primary ready space of the project that has a hole; the keys of the spaces
    started."""
    started: list[str] = []
    async with async_session_factory()() as session:
        async with project_tx(session, project_id):
            spaces = lagging_candidates(await list_spaces(session, project_id, live_only=True))
        for space in spaces:
            if not await has_hole_to_fill(session, project_id, space):
                continue
            try:
                await start.build_again(
                    session,
                    project_id,
                    RecordCapacity(project_id),
                    target=space.target,
                    key=space.space_key,
                    mode=ReindexMode.BACKFILL,
                    batch_size=BATCH_SIZE,
                    idempotency_key=f'embedding_backfill:{space.id}:{slot}',
                    requested_by=BEAT_REQUESTER,
                )
            except RequestRejectedError as busy:
                if not is_job_busy(busy):
                    raise
                continue
            started.append(space.space_key)
    return started


async def tick(*, now: float | None = None) -> TickReport:
    slot = int((time.time() if now is None else now) // SLOT_S)

    async def one(project: TickProject) -> None:
        started = await backfill_project(project.id, slot)
        if started:
            logger.info('embedding_backfill_started', project=project.slug, spaces=started)

    return await for_each_project(EMBEDDING_BACKFILL, one, task=TASK)
