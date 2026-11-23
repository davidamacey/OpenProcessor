"""Keep the counters of ``project_data_sizes`` exact: the reconcile of one project (M16).

The triggers of ``src/db/size_counters.py`` keep the counters as rows change. A table made before the
triggers, a ``TRUNCATE`` outside the trigger's reach, a restored dump or a bug leaves drift; this job
recounts each counted table of one project and adds the difference. Each table is read in one
``REPEATABLE READ`` transaction, in windows of :data:`WINDOW` keys (so no statement runs long and the
job can stop between windows), and the counter is read in the same transaction: the difference between
the recount and the counter is exact at that snapshot, and adding it later composes with every write
made meanwhile (writers add too). A table that does not finish inside :data:`MAX_TABLE_S` is left as it
is and tried again at the next tick; a half count is never written.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Final

from src.db.repos import embedding_spaces, project_sizes as repo
from src.db.repos.project_sizes import Size
from src.db.vector_ddl import SIZED_TARGETS
from src.services.jobs.bound import bound_job_project


if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable
    from contextlib import AbstractAsyncContextManager

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.tasks.runtime.context import JobContext

    Opener = Callable[[], AbstractAsyncContextManager[AsyncSession]]

WINDOW: Final = 50_000
"""Keys per recount statement."""
MAX_TABLE_S: Final = 1200.0
"""The longest one table's recount may run before it is given up for this tick."""
ISOLATION: Final = 'REPEATABLE READ'


async def counted_kinds(session: AsyncSession, project: uuid.UUID) -> list[str]:
    """The tables the project's counters cover: the two shared tables and its live vector tables."""
    spaces = await embedding_spaces.list_spaces(session, project, live_only=True)
    vectors = [s.vector_table.removeprefix('vec.') for s in spaces if s.target in SIZED_TARGETS]
    return [*repo.SHARED_KEYS, *vectors]


async def reconcile_kind(
    open_session: Opener,
    project: uuid.UUID,
    kind: str,
    *,
    window: int = WINDOW,
    max_seconds: float = MAX_TABLE_S,
    should_stop: Callable[[], bool] = lambda: False,
) -> Size | None:
    """Recount one table of one project and add the difference to its counter; the difference applied
    (``Size(0, 0)`` when the counter was right), or ``None`` when the count did not finish."""
    deadline = time.monotonic() + max_seconds
    counted = Size(0, 0)
    async with open_session() as session:
        await session.connection(execution_options={'isolation_level': ISOLATION})
        kept = (await repo.sizes_of(session, project, [kind]))[kind]
        span = await repo.key_span(session, kind)
        low = 0 if span is None else span[0]
        while span is not None and low <= span[1]:
            if should_stop() or time.monotonic() > deadline:
                return None
            part = await repo.recount_window(session, project, kind, low=low, high=low + window)
            counted = Size(counted.bytes + part.bytes, counted.rows + part.rows)
            low += window
    delta = Size(counted.bytes - kept.bytes, counted.rows - kept.rows)
    if delta != Size(0, 0):
        async with open_session() as session:
            await repo.add_correction(session, project, kind, delta)
    return delta


async def reconcile_project(
    open_session: Opener,
    project: uuid.UUID,
    *,
    window: int = WINDOW,
    max_seconds: float = MAX_TABLE_S,
    should_stop: Callable[[], bool] = lambda: False,
    on_kind: Callable[[str, Size | None], Any] | None = None,
) -> dict[str, Size | None]:
    """Reconcile every counted table of the project and drop the counters of a table that is gone."""
    async with open_session() as session:
        wanted = await counted_kinds(session, project)
        present = await repo.tables_present(session, wanted)
        for stale in set(await repo.kept_kinds(session, project)) - set(wanted):
            await repo.forget_kind(session, project, stale)
    result: dict[str, Size | None] = {}
    for kind in present:
        if should_stop():
            break
        result[kind] = await reconcile_kind(
            open_session,
            project,
            kind,
            window=window,
            max_seconds=max_seconds,
            should_stop=should_stop,
        )
        if on_kind is not None:
            await on_kind(kind, result[kind])
    return result


async def run(ctx: JobContext) -> dict[str, Any]:
    """The body of job kind ``project_size_reconcile``."""
    async with bound_job_project(ctx) as project:
        done: dict[str, Any] = {}

        async def progress(kind: str, delta: Size | None) -> None:
            done[kind] = None if delta is None else {'bytes': delta.bytes, 'rows': delta.rows}
            await ctx.progress(len(done), None, 'reconcile', {'tables': dict(done)})

        await reconcile_project(ctx.session, project, should_stop=ctx.cancelled, on_kind=progress)
    return {'tables': done}
