"""The purge of plate text: job kind ``plate_text_purge`` (sinks S1 to S4 of chapter 5).

It removes every reading of the plate-text objects of a project whose effective mode is ``off``, so
what ``raw`` left behind (a mode change stores nothing new but removes nothing itself) is gone for good. A library
that turns ``off`` gets this job from the policy route or from the periodic check
(:mod:`src.services.periodic.plate_text_purge`); the command line starts it too, and is the way to purge a
workspace. The scope follows the marking rule
(:func:`~src.services.curation.plate_text_mode.region_text_marked`): in a library every item, since
each of its readings is plate text by construction; in a workspace the items the active region
profile marks as plate text (``DetectionProfile.plate_text``; its ``parent_classes``, empty
meaning every item), so readings of other objects stay, and a workspace whose profile marks nothing
refuses. A workspace item is in scope by its current class or proposal or by any class a claim ever
gave it, so a relabel does not hide a reading. While the job runs the project's
region stage is paused (:func:`~src.services.curation.region_stage_control.region_stage_held`) and
resumed after, also on a failure. Per chunk of at most :data:`CHUNK` photos, in one transaction under
the erasure guard of the project's row (:mod:`src.services.erasure.runner`, ``erasure.set_guard``):

* the photos' items are locked (ranks 5 and 6 of the lock order), all of them, in key order, so the
  refold below takes no further lock;
* the ``box_texts`` rows of the scoped items go, the vote rows with them (S1);
* the claims of the photos that hold a reading are emptied and keep their ids
  (:mod:`src.db.repos.plate_text_claims`, S3): the withdrawn ones, the claims of an item that has
  vanished and those of an item relabelled out of the marked classes too, because a redo or a relabel
  brings them back;
* the crop OCR lines go with their word copy;
* the items that held a reading are refolded through ``apply``: ``box_state`` loses its text columns (S2)
  and ``txt.put_box_text`` drops the search copy (S4, counted by ``txt.box_text_count``);
* the photos' search documents are rebuilt without the scoped readings, also when a document still holds
  a reading with no item left to refold (a stale one): the count of ``photo_search`` is the photos whose
  document is not the one their record makes without the text on the scoped boxes. Copy text, the
  whole-photo lines, is not plate text and stays (plan 15b).

A library's videos hold plate text too (plan 15 section 4.7). After the photos, the job takes them
in chunks of :data:`VIDEO_CHUNK` rows, each its own transaction: the readings of still boxes (``still_box_texts``) go and the
folded text of their ``region`` boxes is cleared (the boxes stay, as a photo's boxes do), the alerts found by plate
text go (their sightings with them) and, in a purge, so do the person's known vehicles, which are plate text the
person typed. With ``retention_days`` only the boxes whose readings are all older, and the alerts last touched before
the bound, are taken, and the known vehicles stay: they are the person's list, not an aged reading.

The count of every sink is read before and after each chunk and summed in the job's ``erasure_jobs`` row;
the job's result and the audit row (kind ``plate_text``) hold counts only, and a run that stops early
(an error, a cancel) writes the same row flagged ``failed``. The job belongs to the exclusive group
``region_text_write``, so no re-read or vote runs while it does (the lease), and the write gate
(``plate_text_gate``) keeps a new reading out while the mode stays ``off``; the mode and the scope are
read again in every chunk. A killed job resumes after the last finished chunk: a chunk that ran twice finds nothing to
remove the second time.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING

from src.core.logging import get_logger
from src.db.repos import erasure as repo, plate_text_claims as claims, plate_text_purge as rows
from src.db.repos.items import item_keys_of_photos, lock_items
from src.db.repos.photo_locks import lock_photos
from src.db.repos.search_copy import refresh as refresh_search_copy
from src.services.curation.plate_text_mode import marks_plate_text, project_is_library, project_mode
from src.services.curation.region_stage_control import region_stage_held
from src.services.erasure import runner
from src.services.jobs.bound import bound_job_project
from src.services.record.apply import apply
from src.services.record.context import active_region_profile, fold_context


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

CHUNK = runner.CHUNK
STAGE = 'removing plate text'
MOVES = (
    'photos_seen',
    'items_refolded',
    'box_texts_deleted',
    'claims_emptied',
    'crop_lines_deleted',
)
VIDEO_CHUNK = 1_000
VIDEO_MOVES = (
    'video_readings_deleted',
    'video_boxes_cleared',
    'text_alerts_deleted',
    'known_deleted',
)
COUNTED = tuple(f'{when}_{sink}' for when in ('before', 'after') for sink in rows.SINKS)
NAMES = (*MOVES, *VIDEO_MOVES, *COUNTED)
"""The numbers of the job, its result and its audit row."""


class PlateTextPurgeRefusedError(RuntimeError):
    """The library's effective mode is not ``off``: a purge would race the writes of readings."""

    code = 'plate_text_not_off'

    def __init__(self) -> None:
        super().__init__(
            'the purge of plate text runs only while the effective mode is off: '
            'set the library to off (or the deployment ceiling OP_PLATE_TEXT_MAX_MODE to off) first'
        )


class PlateTextNotMarkedError(RuntimeError):
    """A workspace whose active region profile does not mark its regions as plate text: there is
    nothing to scope the purge to, and the write gate holds nothing back."""

    code = 'plate_text_not_marked'

    def __init__(self) -> None:
        super().__init__(
            'the purge of plate text needs an active region profile that marks its regions as '
            'plate text (plate_text): without one the workspace stores readings in off as well'
        )


async def purge_scope(session: AsyncSession, project: uuid.UUID) -> tuple[str, ...]:
    """The lower-case item classes whose boxes are plate text (empty: every item): every item
    of a library, the marking profile's ``parent_classes`` in a workspace. The rule of
    :func:`~src.services.curation.plate_text_mode.region_text_marked`, with the workspace's
    profile kept for its classes.

    Raises:
        PlateTextNotMarkedError: a workspace whose active region profile does not mark identity
            text.
    """
    if await project_is_library(session, project):
        return ()
    profile = await active_region_profile(session, project)
    if profile is None or not marks_plate_text(profile):
        raise PlateTextNotMarkedError
    return tuple(sorted(name.lower() for name in profile.parent_classes))


async def _require_off(session: AsyncSession, project: uuid.UUID) -> None:
    if await project_mode(session, project) != 'off':
        raise PlateTextPurgeRefusedError


async def purge_chunk(
    session: AsyncSession,
    project: uuid.UUID,
    photos: list[int],
    classes: tuple[str, ...],
    retention_days: int | None = None,
) -> dict[str, int]:
    """Remove every reading of the scoped items of the photos and count the sinks before and after;
    the numbers of the chunk by name (:data:`NAMES`). Runs in the caller's transaction, whose erasure
    guard is set. With ``retention_days`` only the items whose readings are all older than that many
    days are in scope (the retention run)."""
    items = await rows.scoped_items(session, project, photos, classes)
    if retention_days is not None:
        items = await rows.items_read_before(session, project, items, retention_days)
    before = await rows.chunk_counts(session, project, photos, items)
    moves = dict.fromkeys(MOVES, 0)
    moves['photos_seen'] = len(photos)
    if any(before.values()):
        affected = await rows.affected_items(session, project, items)
        await lock_photos(session, photos)
        await lock_items(session, await item_keys_of_photos(session, photos))
        moves['box_texts_deleted'] = await rows.delete_box_texts(session, project, affected)
        moves['claims_emptied'] = await claims.empty_reading_claims(session, project, photos, items)
        moves['crop_lines_deleted'] = await rows.delete_crop_lines(session, project, affected)
        if affected:
            await apply(
                session, project, item_keys=affected, context=await fold_context(session, project)
            )
            moves['items_refolded'] = len(affected)
        if affected or before['photo_search']:
            await refresh_search_copy(session, photos)
    after = await rows.chunk_counts(session, project, photos, items)
    return {
        **moves,
        **{f'before_{k}': v for k, v in before.items()},
        **{f'after_{k}': v for k, v in after.items()},
    }


async def purge_video_chunk(
    session: AsyncSession, project: uuid.UUID, retention_days: int | None = None
) -> dict[str, int]:
    """Remove up to :data:`VIDEO_CHUNK` rows of each video store of the project and count them by name
    (:data:`VIDEO_MOVES`); all zero means nothing is left to take. Runs in the caller's transaction. A purge takes every
    reading, every box that still holds a folded text, every text alert and every known vehicle; with
    ``retention_days`` only the readings of boxes whose readings are all older and the alerts last touched before the
    bound (the known vehicles stay)."""
    moves = dict.fromkeys(VIDEO_MOVES, 0)
    if retention_days is None:
        keys = await rows.delete_video_readings(session, project, VIDEO_CHUNK)
        moves['video_readings_deleted'] = len(keys)
        cleared = await rows.clear_box_text(session, project, sorted(set(keys)))
        moves['video_boxes_cleared'] = cleared + await rows.clear_text_boxes(
            session, project, VIDEO_CHUNK
        )
        moves['known_deleted'] = await rows.delete_known(session, project, VIDEO_CHUNK)
    else:
        boxes = await rows.boxes_read_before(session, project, retention_days, VIDEO_CHUNK)
        moves['video_readings_deleted'] = await rows.delete_readings_of(session, project, boxes)
        moves['video_boxes_cleared'] = await rows.clear_box_text(session, project, boxes)
    moves['text_alerts_deleted'] = await rows.delete_text_alerts(
        session, project, VIDEO_CHUNK, retention_days
    )
    return moves


async def count_project(
    session: AsyncSession, project: uuid.UUID, classes: tuple[str, ...] = ()
) -> dict[str, int]:
    """What the project's scoped items still hold per sink (:data:`rows.SINKS`): the chunk counts of
    every page of photos, summed; read only. The dry run prints it and the command checks it is zero
    afterwards."""
    totals = dict.fromkeys(rows.SINKS, 0)
    if await project_is_library(session, project):
        totals.update(await rows.video_counts(session, project))
    after = 0
    while photos := await rows.photo_page(session, project, after, CHUNK):
        items = await rows.scoped_items(session, project, photos, classes)
        found = await rows.chunk_counts(session, project, photos, items)
        totals = {sink: totals[sink] + found[sink] for sink in totals}
        after = photos[-1]
    return totals


async def _walk(
    ctx: JobContext,
    project: uuid.UUID,
    row: repo.JobRow,
    after: int,
    paused: bool,
    retention_days: int | None,
) -> tuple[repo.JobRow, bool]:
    """The chunks, in photo key order, each its own transaction; the row with its counts and whether
    every photo was reached (a cancel stops at a chunk boundary and says no). The scope is read
    again in every chunk, so a workspace profile changed during a long run is followed, and one that
    no longer marks plate text stops the run."""
    finished = False
    while not finished and not ctx.cancelled():
        async with ctx.session() as session:
            if retention_days is None:
                await _require_off(session, project)
            photos = await rows.photo_page(session, project, after, CHUNK)
            finished = not photos
            if photos:
                classes = await purge_scope(session, project)
                await repo.set_guard(session, row.id)
                counts = runner.added(
                    row.counts,
                    **await purge_chunk(session, project, photos, classes, retention_days),
                )
                await repo.finish_chunk(session, project, row.id, counts, [])
        if photos:
            row = repo.JobRow(row.id, row.project_id, row.state, counts, row.pending_files)
            after = photos[-1]
            await ctx.checkpoint({'after': after, 'paused': int(paused)})
            await ctx.progress(row.counts['photos_seen'], None, STAGE, row.counts)
    return row, finished


async def _walk_video(
    ctx: JobContext, project: uuid.UUID, row: repo.JobRow, retention_days: int | None
) -> tuple[repo.JobRow, bool]:
    """The video chunks of a library, each its own transaction, until one takes nothing; the row with its counts and
    whether the end was reached (a cancel stops at a chunk boundary and says no). A workspace holds no video: nothing
    runs for it."""
    async with ctx.session() as session:
        if not await project_is_library(session, project):
            return row, True
    while not ctx.cancelled():
        async with ctx.session() as session:
            if retention_days is None:
                await _require_off(session, project)
            await repo.set_guard(session, row.id)
            moves = await purge_video_chunk(session, project, retention_days)
            if not any(moves.values()):
                return row, True
            counts = runner.added(row.counts, **moves)
            await repo.finish_chunk(session, project, row.id, counts, [])
        row = repo.JobRow(row.id, row.project_id, row.state, counts, row.pending_files)
        await ctx.progress(row.counts.get('photos_seen', 0), None, STAGE, row.counts)
    return row, False


def _retention_days(ctx: JobContext) -> int | None:
    """The job's ``retention_days`` parameter: set by the daily retention tick, absent for the purge of a mode
    that is ``off``."""
    days = ctx.params.get('retention_days')
    return None if days is None else int(days)


async def run_purge_job(ctx: JobContext) -> dict[str, int]:
    """``plate_text_purge``: chunks of photos in key order, each its own transaction, with the
    region stage held; the numbers of the whole job (:data:`NAMES`). With the parameter
    ``retention_days`` (the retention tick) it removes only the readings older than that, in any mode, and
    holds nothing: a new reading is newer than the bound and the job's exclusive group stops a re-read."""
    retention_days = _retention_days(ctx)
    async with bound_job_project(ctx) as project:
        async with ctx.session() as session:
            if retention_days is None:
                await _require_off(session, project)
            await purge_scope(session, project)
        resume = ctx.resume_from or {}
        row = await runner.open_row(ctx.job_id, project, runner.PLATE_TEXT)
        if row.state == repo.RUNNING:
            row = await _run_held(ctx, project, row, resume, retention_days)
        totals = runner.sum_rows([row], NAMES)
    logger.info('plate_text_purge', **totals)
    return totals


async def _run_held(
    ctx: JobContext,
    project: uuid.UUID,
    row: repo.JobRow,
    resume: dict[str, int],
    retention_days: int | None,
) -> repo.JobRow:
    """Walk the chunks with the region stage held, then settle the erasure row: ``done`` and audited
    when every photo was reached, ``failed`` and audited (counts so far) on an error or a cancel.
    Whether this run made the pause is checkpointed before the first chunk, so a run that dies in
    the first chunk and resumes still lifts the pause it made."""
    settled = False
    try:
        ours = None if 'paused' not in resume else bool(resume['paused'])
        after = int(resume.get('after', 0))
        with region_stage_held(ours) if retention_days is None else nullcontext(False) as paused:
            await ctx.checkpoint({'after': after, 'paused': int(paused)})
            row, finished = await _walk(ctx, project, row, after, paused, retention_days)
            if finished:
                row, finished = await _walk_video(ctx, project, row, retention_days)
        if finished:
            await runner.finish(ctx.job_id, runner.PLATE_TEXT, NAMES)
        else:
            await runner.fail(ctx.job_id, runner.PLATE_TEXT, NAMES)
        settled = True
    finally:
        if not settled:
            await runner.fail(ctx.job_id, runner.PLATE_TEXT, NAMES)
    return row
