"""The body of job kind ``library_print_sweep``: delete the files of stale and superseded print outputs.

The walk is a keyset over the done outputs that still have a file (``ix_print_outputs_file``), a page at a
time. A page's outputs are judged together: two reads for the documents (``print_outputs.sweep_facts`` and
``stale.stale_print_keys``). An output goes when its document is stale (an erased photo, a person no longer
shown) or when a newer done output of the same document exists. The file goes first and the row after
(``file_deleted_at``), so a sweep killed between the two finds the output again and deletes nothing twice; a
file that is already gone is not an error. The cursor is the job's checkpoint, so a resumed sweep continues
where it stopped. The file route starts this job when it answers ``410 print_output_stale``, an export starts
it when it ends, and a tick starts it every ten minutes in each library with an output that has a file.

A deleted document takes its output rows with it (the cascade), so the route that deletes a document removes
the files itself before the rows are gone (``print_documents.output_files_of``).
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from src.clients.storage.roots import build_rooted_store
from src.config.storage import storage_root_paths
from src.db.repos import print_documents, print_outputs
from src.db.session import async_session_factory
from src.services.jobs.bound import bound_job_project
from src.services.library.memories.eligibility import eligibility
from src.services.library.prints import stale
from src.services.periodic.runner import start_job_or_busy


if TYPE_CHECKING:
    from src.tasks.runtime.context import JobContext

KIND: Final = 'library_print_sweep'
PAGE: Final = 100


async def queue_sweep(project: uuid.UUID) -> None:
    """Start the sweep; one already queued or running is enough (the busy answer is not an error)."""
    await start_job_or_busy(project, KIND, f'{KIND}:{uuid.uuid4()}', requested_by='api')


def doomed_outputs(
    page: list[print_documents.OutputFile],
    facts: dict[int, print_outputs.SweepFacts],
    stale_documents: set[int],
) -> list[print_documents.OutputFile]:
    """The outputs of ``page`` whose file is to go: those of a stale document, and those with a newer done
    output beside them."""
    return [
        o
        for o in page
        if o.print_key in stale_documents
        or (
            (found := facts.get(o.print_key)) is not None
            and found.newest_done is not None
            and o.output_key < found.newest_done
        )
    ]


@dataclass(frozen=True)
class _Judged:
    """One page of the walk and the outputs of it whose file is to go."""

    page: list[print_documents.OutputFile]
    doomed: list[print_documents.OutputFile]


async def _judge(ctx: JobContext, project: uuid.UUID, after: int) -> _Judged:
    async with async_session_factory()() as session:
        rules = await eligibility(session, project)
    async with ctx.session() as session:
        page = await print_documents.output_files_page(session, project, after, PAGE)
        keys = sorted({o.print_key for o in page})
        facts = await print_outputs.sweep_facts(session, project, keys)
        held = [stale.Held(k, f.n_photos) for k, f in facts.items()]
        gone = await stale.stale_print_keys(session, project, rules, held)
    return _Judged(page, doomed_outputs(page, facts, gone))


async def run(ctx: JobContext) -> dict[str, Any]:
    """Sweep the job's project: the files of stale and superseded outputs."""
    if ctx.project_id is None:
        raise ValueError('print outputs belong to a project')
    project = ctx.project_id
    store = build_rooted_store(storage_root_paths())
    cursor = int((ctx.resume_from or {}).get('after', 0))
    counts = {'scanned': 0, 'swept': 0}
    async with bound_job_project(ctx):
        while not ctx.cancelled():
            judged = await _judge(ctx, project, cursor)
            if not judged.page:
                break
            for output in judged.doomed:
                await asyncio.to_thread(store.delete_prefix, output.output_key_store)
            if judged.doomed:
                async with ctx.session() as session:
                    gone = [o.output_key for o in judged.doomed]
                    counts['swept'] += len(await print_documents.mark_outputs_swept(session, gone))
            counts['scanned'] += len(judged.page)
            cursor = judged.page[-1].output_key
            await ctx.checkpoint({'after': cursor})
    return counts
