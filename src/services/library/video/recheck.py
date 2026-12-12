"""What an upgrade changes for the items already stored, set going again by the nightly health check.

* Analysed videos the analysis would refuse today are put back to wait so it refuses them in plain words. A
  refusal that the registered facts decide (``domain.video_analysis.refusal_from_facts``) is new in a release; a
  video analysed before it (a clip of no duration "analysed" in zero windows) still reads done. The check puts
  each such video's ledger row back to ``pending``; the dispatcher queues it, the analysis job's own check
  refuses it, and the video says why. One pass reads the library by key, a page at a time, and stops at the
  check's time limit; the next night goes on from the start, and a video refused meanwhile is ``failed``, so it
  is never found again.
* Analysed videos whose analysis was made by an older method (``ANALYSIS_VERSION``: the poster rule, the sampling)
  are flagged to start again by the same flag as ``POST {L}/videos/analyse``, so the dispatcher analyses them
  again. A night looks at most at :data:`OUTDATED_PER_NIGHT` of them, so the videos a person can search stay
  searchable while the rest are redone; a video flagged is never found again by the method that made it (the read
  leaves out the flagged), and one whose new run would drop stored results is left alone and recorded.
* Analysed videos with no storyboard, or one made under an older method of the job (``STORYBOARD_VERSION``, recorded in
  the stored value), get one started: the analysis starts the storyboard once, and a run that failed left the video
  with none until it was analysed again; prepare-ahead retries only the videos about to be shown. The job writes the
  new sheets over the old, so a method change rebuilds a library without a manual step, over as many nights as the
  limit below needs. The attempt is the one the retry rule allows
  (``domain/prepare_retry``): a first one, one whose wait is over, none for a live attempt or a failure final under
  the method in use. A night starts at most :data:`STORYBOARDS_PER_NIGHT` and walks the rest by key to its limit.
* The motion photos of the library are read again: ``library_motion_photos`` walks the analysis ledger, so a photo
  read before a change of the motion analyser (or left ``failed``) is on its work list, but the job starts only
  after a photo run; the check starts it, so an upgrade needs no new photo.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Final

from sqlalchemy.exc import SQLAlchemyError

from src.core.exceptions import RequestRejectedError
from src.core.logging import get_logger
from src.db.repos.analysers import LedgerEntry, record_ledger
from src.db.repos.video_dispatch_reads import outdated_videos, refusable_done
from src.db.repos.video_prepare_reads import outdated_storyboard
from src.db.repos.video_reanalysis_reads import choices_of
from src.domain import prepare_retry as retry
from src.domain.video_analysis import ANALYSIS_VERSION
from src.services.curation import video_processing_facts
from src.services.curation.ingest_detector import IngestProfileUnresolvedError
from src.services.curation.processing_store import StoredChoiceInvalidError
from src.services.library.metadata import motion_photos
from src.services.library.video import prepare_ahead
from src.services.library.video.analyse_choice import choice_inputs
from src.services.library.video.reanalyse import flag_for_analysis, plan_opening, record_skipped
from src.services.library.video.register import ANALYSER_KIND, video_analyser


if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable

    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

PAGE: Final = 200
OUTDATED_PAGE: Final = 20
"""Videos reset in one transaction: each takes its frames, faces and vectors with it."""
OUTDATED_PER_NIGHT: Final = 200
STORYBOARD_PAGE: Final = 50
STORYBOARDS_PER_NIGHT: Final = 200


async def requeue_refusable(
    ctx: JobContext, project: uuid.UUID, *, should_stop: Callable[[], bool]
) -> int:
    """Set ``pending`` the ledger row of every analysed video the analysis would refuse by its facts; the number
    put back. ``should_stop``: the run's time limit or a cancel."""
    after = 0
    total = 0
    while not should_stop():
        async with ctx.session() as session:
            keys = await refusable_done(session, project, after, PAGE)
        if not keys:
            break
        async with ctx.session() as session:
            analyser = await video_analyser(session)
            await record_ledger(
                session, project, [LedgerEntry(k, ANALYSER_KIND, analyser, 'pending') for k in keys]
            )
        total += len(keys)
        after = keys[-1]
    if total:
        logger.info('video_refusable_requeued', project=str(project), videos=total)
    return total


async def requeue_outdated(
    ctx: JobContext, project: uuid.UUID, *, should_stop: Callable[[], bool]
) -> int:
    """Open up to :data:`OUTDATED_PER_NIGHT` analysed videos whose analysis was made by an older method: each is
    flagged to start its analysis from zero and its ledger row set ``pending`` (the same flag as
    ``POST {L}/videos/analyse``, which drops nothing until the new run's first window). A video whose run would
    replace or drop stored outputs is not opened: its ``video_reanalysis`` row says so, the read skips it from then
    on, and it counts against the night's budget like an opened one. The number looked at. ``should_stop``: the
    run's time limit or a cancel."""
    try:
        async with ctx.session() as session:
            inputs = await choice_inputs(session, project)
    except (
        StoredChoiceInvalidError,
        IngestProfileUnresolvedError,
        video_processing_facts.ModelUnreadableError,
    ):
        return 0  # what the run would drop is not known now: nothing is opened tonight
    after = 0
    total = 0
    while total < OUTDATED_PER_NIGHT and not should_stop():
        async with ctx.session() as session:
            videos = await outdated_videos(
                session,
                project,
                ANALYSIS_VERSION,
                after,
                min(OUTDATED_PAGE, OUTDATED_PER_NIGHT - total),
            )
            if not videos:
                break
            rows = await choices_of(session, project, [v.photo_key for v in videos])
            opening = plan_opening(inputs, rows, asked=None, confirm=False)
            await flag_for_analysis(session, project, [v.photo_key for v in opening.opened])
            await record_skipped(session, project, [v.photo_key for v in opening.skipped])
        total += len(videos)
        after = videos[-1].photo_key
    if total:
        logger.info('video_outdated_requeued', project=str(project), videos=total)
    return total


async def start_outdated_storyboards(
    ctx: JobContext,
    project: uuid.UUID,
    *,
    should_stop: Callable[[], bool],
    clock: Callable[[], float] = time.time,
) -> int:
    """Start the storyboard of up to :data:`STORYBOARDS_PER_NIGHT` analysed videos that have none or an outdated one, each by the attempt
    the retry rule allows; the number started. ``should_stop``: the run's time limit or a cancel."""
    after = 0
    started = 0
    while started < STORYBOARDS_PER_NIGHT and not should_stop():
        async with ctx.session() as session:
            found = await outdated_storyboard(session, project, after, STORYBOARD_PAGE)
            attempts = await prepare_ahead.storyboard_attempts_of(session, project, found)
        if not found:
            break
        for video in found:
            if started >= STORYBOARDS_PER_NIGHT:
                break
            digest = retry.storyboard_digest(video.facts)
            key = retry.next_attempt(video.photo_key, digest, attempts, clock())
            if key is not None and await prepare_ahead.start_storyboard(project, video, key):
                started += 1
        after = found[-1].photo_key
    if started:
        logger.info('video_storyboards_started', project=str(project), videos=started)
    return started


async def start_motion_read(ctx: JobContext, project: uuid.UUID) -> bool:
    """Start ``library_motion_photos`` as a follow-up of the check; ``True`` when started. A job already live
    walks the same work list, and a start that fails does not fail the check: the next night starts it again."""
    try:
        return await motion_photos.start_after_run(project, ctx.job_id)
    except (RequestRejectedError, SQLAlchemyError, OSError) as exc:
        logger.warning('motion_photos_not_started', project=str(project), error=str(exc))
        return False
