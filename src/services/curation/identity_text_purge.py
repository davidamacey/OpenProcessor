"""The purge of text on an object: job kind ``identity_text_purge`` (sinks S1 to S5 of chapter 5).

It removes every reading of a library whose effective mode is ``off``, so what ``raw`` left behind (a
mode change from ``raw`` to ``off`` keeps stored data until this runs) is gone for good. Per chunk of
at most :data:`CHUNK` photos, in one transaction under the erasure guard of the project's row
(:mod:`src.services.erasure.runner`, ``erasure.set_guard``):

* the photos and their items are locked (ranks 5 and 6 of the lock order);
* the ``box_texts`` rows of the items go, the vote rows with them (S1);
* the ``box_text_set`` claims go, and a box whose ``box_created`` claim holds text has its claim chain
  rewritten without the text (S3, :mod:`src.db.repos.identity_text_claims`);
* the items that held a reading are refolded through ``apply``: ``box_state`` loses its text columns (S2)
  and ``txt.put_box_text`` drops the search copy (S4);
* the whole-photo lines on a box go and the photos' search documents are rebuilt (S5).

The count of every sink is read before and after each chunk and summed in the job's ``erasure_jobs`` row;
the job's result and the audit row (kind ``identity_text``) hold counts only. The job belongs to the
exclusive group ``region_text_write``, so no re-read or vote runs while it does (the lease), and the
write gate (``identity_text_gate``) keeps a new reading out while the mode stays ``off``; the mode is
read again in every chunk. A killed job resumes after the last finished chunk: a chunk that ran twice
finds nothing to remove the second time.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.core.logging import get_logger
from src.db.repos import (
    erasure as repo,
    identity_text_claims as claims,
    identity_text_purge as rows,
)
from src.db.repos.items import item_keys_of_photos, lock_items
from src.db.repos.photo_locks import lock_photos
from src.services.curation.identity_text_mode import project_mode
from src.services.curation.identity_text_scrub import remove_lines_on_boxes
from src.services.erasure import runner
from src.services.jobs.bound import bound_job_project
from src.services.record.apply import apply
from src.services.record.context import fold_context


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

CHUNK = runner.CHUNK
STAGE = 'removing text on objects'
MOVES = (
    'photos_seen',
    'items_refolded',
    'box_texts_deleted',
    'claims_text_set_deleted',
    'claims_rewritten',
    'lines_removed',
)
COUNTED = tuple(f'{when}_{sink}' for when in ('before', 'after') for sink in rows.SINKS)
NAMES = (*MOVES, *COUNTED)
"""The numbers of the job, its result and its audit row."""


class IdentityTextPurgeRefusedError(RuntimeError):
    """The library's effective mode is not ``off``: a purge would race the writes of readings."""

    code = 'identity_text_not_off'

    def __init__(self) -> None:
        super().__init__(
            'the purge of text on objects runs only while the effective mode is off: '
            'set the library to off (or the deployment ceiling OP_IDENTITY_TEXT_MAX_MODE to off) first'
        )


async def _require_off(session: AsyncSession, project: uuid.UUID) -> None:
    if await project_mode(session, project) != 'off':
        raise IdentityTextPurgeRefusedError


async def purge_chunk(
    session: AsyncSession, project: uuid.UUID, photos: list[int]
) -> dict[str, int]:
    """Remove every reading from the photos and count the sinks before and after; the numbers of the
    chunk by name (:data:`NAMES`). Runs in the caller's transaction, whose erasure guard is set."""
    items = await item_keys_of_photos(session, photos)
    before = await rows.chunk_counts(session, photos, items)
    moves = dict.fromkeys(MOVES, 0)
    moves['photos_seen'] = len(photos)
    if any(before.values()):
        affected = await rows.affected_items(session, project, photos)
        await lock_photos(session, photos)
        await lock_items(session, affected)
        moves['box_texts_deleted'] = await rows.delete_box_texts(session, project, affected)
        moves['claims_text_set_deleted'] = await claims.delete_text_set_claims(
            session, project, photos
        )
        moves['claims_rewritten'] = await claims.rewrite_text_created_claims(
            session, project, photos
        )
        if affected:
            await apply(
                session, project, item_keys=affected, context=await fold_context(session, project)
            )
            moves['items_refolded'] = len(affected)
        moves['lines_removed'] = await remove_lines_on_boxes(session, project, items)
    after = await rows.chunk_counts(session, photos, items)
    return {
        **moves,
        **{f'before_{k}': v for k, v in before.items()},
        **{f'after_{k}': v for k, v in after.items()},
    }


async def count_project(session: AsyncSession, project: uuid.UUID) -> dict[str, int]:
    """What the whole project still holds per sink (:data:`rows.SINKS`): the chunk counts of every page
    of photos, summed; read only. The dry run prints it and the command checks it is zero afterwards."""
    totals = dict.fromkeys(rows.SINKS, 0)
    after = 0
    while photos := await rows.photo_page(session, project, after, CHUNK):
        found = await rows.chunk_counts(session, photos, await item_keys_of_photos(session, photos))
        totals = {sink: totals[sink] + found[sink] for sink in totals}
        after = photos[-1]
    return totals


async def run_purge_job(ctx: JobContext) -> dict[str, int]:
    """``identity_text_purge``: chunks of photos in key order, each its own transaction; the numbers
    of the whole job (:data:`NAMES`)."""
    async with bound_job_project(ctx) as project:
        async with ctx.session() as session:
            await _require_off(session, project)
        after = int((ctx.resume_from or {}).get('after', 0))
        row = await runner.open_row(ctx.job_id, project, runner.IDENTITY_TEXT)
        finished = row.state != repo.RUNNING
        while not finished and not ctx.cancelled():
            async with ctx.session() as session:
                await _require_off(session, project)
                photos = await rows.photo_page(session, project, after, CHUNK)
                finished = not photos
                if photos:
                    await repo.set_guard(session, row.id)
                    counts = runner.added(row.counts, **await purge_chunk(session, project, photos))
                    await repo.finish_chunk(session, project, row.id, counts, [])
            if photos:
                row = repo.JobRow(row.id, row.project_id, row.state, counts, row.pending_files)
                after = photos[-1]
                await ctx.checkpoint({'after': after})
                await ctx.progress(row.counts['photos_seen'], None, STAGE, row.counts)
        if finished and row.state == repo.RUNNING:
            await runner.finish(ctx.job_id, runner.IDENTITY_TEXT, NAMES)
        totals = runner.sum_rows([row], NAMES)
    logger.info('identity_text_purge', **totals)
    return totals
