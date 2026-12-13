"""``op.periodic.embedding_backfill``: fill the holes of the spaces that are not primary.

Ingest writes the primary spaces only, and a refreshed photo's old vectors are deleted in every live frame space
(``docs/design/changed_file_same_photo_plan.md`` section 5), so a ready optional or candidate space falls behind its
library: a photo added or edited since its build has no vector in it. The record of that is the absence of the row,
which is also what a backfill reads (:func:`~src.db.repos.reindex_reads.page_sql`, ``missing_only``). This tick asks
the switch's question for each such space (one key-ordered walk that stops at the first hole), except that a
subject with a ``vector_gaps`` row is left out (:func:`has_hole_to_fill`), and where there is a hole it starts the
same ``embedding_reindex`` backfill job the ``POST .../build`` route starts
(:func:`~src.services.embedding_spaces.start.build_again`).

The same tick keeps every ready space's vchordrq index present, valid and sized for its rows
(:func:`src.domain.vector_index.needs_index_work`). The lists of an IVF index are fixed at build ("the centroids
never move", https://vchord.pgsty.com/docs/vchord/usage/indexing/), so a space whose row estimate left its band
(Immich's rule and slack) gets a ``relist`` run of the same job, which rebuilds only the index beside the live one
and swaps it in; a space with no valid index (ingest fills a primary space and never builds one; a build that was
killed leaves an invalid one) gets the same run once its table is past the size an exact search serves. The tables'
row estimates and index states come from one catalogue read per project. At most :data:`MAX_INDEX_RUNS_PER_TICK`
runs start per project and tick, the biggest tables first, so the hundreds of spaces an upgrade finds unindexed
are built over several ticks instead of flooding the job queue with concurrent builds. A space whose last index
run failed is left out for a window that doubles with each failure in a row, up to a cap
(:func:`~src.domain.vector_index.in_relist_backoff`), so tables that fail every build do not spend the bound
and starve the smaller ones.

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
from src.db.repos import embedding_reindex_runs as reindex_runs, reindex_reads as reads
from src.db.repos.embedding_spaces import list_spaces
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import EmbeddingSpaceError, Role, Status, Target
from src.domain.vector_index import RELIST_OUTCOMES_READ, in_relist_backoff, needs_index_work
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
MAX_INDEX_RUNS_PER_TICK = 8
"""The index runs a project starts in one tick. Each is a ``CREATE INDEX CONCURRENTLY`` with ``build_threads`` (8)
workers and its own ``maintenance_work_mem``, and the tick runs every ten minutes: eight builds at a time is
what the job workers and the database host take without slowing ingest and search, and the biggest tables, the
ones a slow search hurts, go first."""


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


async def _held_back(
    session: AsyncSession, project_id: uuid.UUID, spaces: list[SpaceRow], now: float
) -> set[uuid.UUID]:
    """The spaces whose recent index runs failed and whose back-off window has not ended (one read)."""
    async with project_tx(session, project_id):
        outcomes = await reindex_runs.relist_outcomes(
            session, [s.id for s in spaces], per_space=RELIST_OUTCOMES_READ
        )
    return {space for space, runs in outcomes.items() if in_relist_backoff(runs, now)}


async def index_work(
    session: AsyncSession, project_id: uuid.UUID, spaces: list[SpaceRow], now: float
) -> list[SpaceRow]:
    """The ready spaces whose index is missing, invalid or sized for other rows, the biggest table first, without
    those in back-off after failed runs (two reads for the project's spaces, never a query per space)."""
    ready = [s for s in spaces if s.status is Status.READY]
    if not ready:
        return []
    async with project_tx(session, project_id):
        states = await reads.index_states(session, [s.vector_table for s in ready])
    wanted: list[tuple[int, SpaceRow]] = []
    held = await _held_back(session, project_id, ready, now)
    for space in ready:
        state = states[space.vector_table]
        if space.id not in held and needs_index_work(
            space.vector_index.lists, state.rows, exists=state.has_index, valid=state.valid
        ):
            wanted.append((state.rows, space))
    return [s for _, s in sorted(wanted, key=lambda pair: -pair[0])]


async def _start(
    session: AsyncSession, project_id: uuid.UUID, space: SpaceRow, mode: ReindexMode, key: str
) -> bool:
    """Start one run; ``False`` when the space's job is busy or the registry refuses the space (a typed refusal
    is one warning line, the next tick asks again, and the project's other spaces still start)."""
    try:
        await start.build_again(
            session,
            project_id,
            RecordCapacity(project_id),
            target=space.target,
            key=space.space_key,
            mode=mode,
            batch_size=BATCH_SIZE,
            idempotency_key=key,
            requested_by=BEAT_REQUESTER,
        )
    except RequestRejectedError as busy:
        if not is_job_busy(busy):
            raise
        return False
    except EmbeddingSpaceError as refused:
        logger.warning(
            'embedding_backfill_refused',
            space=space.space_key,
            mode=mode.value,
            code=refused.code,
            detail=refused.detail,
        )
        return False
    return True


async def backfill_project(project_id: uuid.UUID, slot: int, now: float) -> list[str]:
    """Start the backfill of each non-primary ready space of the project that has a hole; the keys of the spaces
    started."""
    started: list[str] = []
    async with async_session_factory()() as session:
        async with project_tx(session, project_id):
            live = await list_spaces(session, project_id, live_only=True)
        relisted: set[uuid.UUID] = set()
        for space in await index_work(session, project_id, live, now):
            if len(relisted) == MAX_INDEX_RUNS_PER_TICK:
                break
            key = f'vector_relist:{space.id}:{slot}'
            if await _start(session, project_id, space, ReindexMode.RELIST, key):
                relisted.add(space.id)
                started.append(f'{space.space_key} (relist)')
        for space in lagging_candidates(live):
            if space.id in relisted or not await has_hole_to_fill(session, project_id, space):
                continue
            key = f'embedding_backfill:{space.id}:{slot}'
            if await _start(session, project_id, space, ReindexMode.BACKFILL, key):
                started.append(space.space_key)
    return started


async def tick(*, now: float | None = None) -> TickReport:
    now = time.time() if now is None else now
    slot = int(now // SLOT_S)

    async def one(project: TickProject) -> None:
        started = await backfill_project(project.id, slot, now)
        if started:
            logger.info('embedding_backfill_started', project=project.slug, spaces=started)

    return await for_each_project(EMBEDDING_BACKFILL, one, task=TASK)
