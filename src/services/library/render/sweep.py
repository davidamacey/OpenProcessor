"""The body of job kind ``library_render_sweep``: record stale renders and delete their files.

The walk is a keyset over the done renders that still have a file (``ix_renders_file``), a page at a
time. A page is judged by ``stale.stale_render_keys`` (two reads for the page). For each stale render
the file goes first and the row after (``status`` ``stale``, ``stale_at``, ``file_deleted_at`` in one
statement), so a sweep killed between the two finds the render again and deletes nothing twice: a
file that is already gone is not an error. The cursor is the job's checkpoint, so a resumed sweep
continues where it stopped. The file route enqueues this job when it answers ``410 render_stale``,
and a tick starts it every ten minutes in each library that has a render with a file.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Final

from src.clients.storage.roots import build_rooted_store
from src.config.storage import storage_root_paths
from src.db.repos import renders
from src.db.session import async_session_factory
from src.services.jobs.bound import bound_job_project
from src.services.library.memories.eligibility import eligibility
from src.services.library.render import stale


if TYPE_CHECKING:
    import uuid

    from src.tasks.runtime.context import JobContext

PAGE: Final = 100


async def run(ctx: JobContext) -> dict[str, Any]:
    """Sweep the job's project."""
    if ctx.project_id is None:
        raise ValueError('renders belong to a project')
    async with bound_job_project(ctx):
        return await _sweep(ctx, ctx.project_id)


async def _sweep(ctx: JobContext, project: uuid.UUID) -> dict[str, Any]:
    store = build_rooted_store(storage_root_paths())
    after = int((ctx.resume_from or {}).get('after', 0))
    scanned = swept = 0
    while not ctx.cancelled():
        async with async_session_factory()() as session:
            e = await eligibility(session, project)
        async with ctx.session() as session:
            page = await renders.files_page(session, project, after, PAGE)
            if not page:
                break
            doomed = await stale.stale_render_keys(session, project, e, page)
        for render in page:
            if render.render_key in doomed:
                await asyncio.to_thread(store.delete_prefix, render.output_key)
        if doomed:
            async with ctx.session() as session:
                swept += len(await renders.mark_swept(session, sorted(doomed)))
        scanned += len(page)
        after = page[-1].render_key
        await ctx.checkpoint({'after': after})
    return {'scanned': scanned, 'swept': swept}
