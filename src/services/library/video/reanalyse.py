"""``POST {L}/videos/analyse``: analyse the chosen videos again.

The selection's videos go back to the start of their analysis: their frames, faces, text lines, vectors and
object tracks are dropped, except a frame that holds a face a person confirmed (that decision stays, and the new
analysis writes the frame again in place), their resume point is cleared, their ledger row set ``pending`` and their face rows put back to the start:
``face_detector`` ``pending`` and ``face_grouping`` forgotten (it is written again when the new analysis finishes,
so a person rule never passes a video whose new faces are not placed).
The dispatcher then queues them in its order; the answer is the job of the first of them, so the person sees it
start. A video whose analysis job is running is left alone (it is being analysed now).

The same reset (:func:`reset_to_pending`) opens the videos an older analysis method made again after an upgrade: the
nightly health check calls it (``recheck.requeue_outdated``) and the dispatcher queues them like any other.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.config.project_context import current_project
from src.core.exceptions import RequestRejectedError
from src.db.repos import video_dispatch_reads as reads
from src.db.repos.analysers import LedgerEntry, face_detector_analyser, forget_ledger, record_ledger
from src.db.repos.video_frames import WindowSpaces, primary_spaces, reset_for_analysis
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import Target
from src.domain.video_words import NO_VIDEO_WORDS, already_analysing_words
from src.domain.wire_ids import to_wire
from src.schemas.curation.config_common import JobRefWire
from src.services import engine_inference
from src.services.jobs.service import start_job
from src.services.library import annotations as photo_acts, query
from src.services.library.video.register import ANALYSER_KIND, video_analyser


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.schemas.curation.library_organise import LibrarySelection

KIND: Final = 'library_video_analyse'
LABEL: Final = 'Video analysis'
MAX_VIDEOS: Final = 1_000
"""At most this many videos per request; a larger selection is refused (422) rather than queued whole."""


async def reset_to_pending(
    session: AsyncSession, project: uuid.UUID, lock_key: int, videos: Sequence[reads.VideoRef]
) -> None:
    """Send ``videos`` back to the start of their analysis and set their ledger rows ``pending`` (inside
    ``project_tx``)."""
    spaces = await primary_spaces(session, project)
    await reset_for_analysis(
        session,
        lock_key,
        [v.photo_key for v in videos],
        WindowSpaces(spaces[Target.VIDEO_FRAME], spaces.get(Target.FACE)),
    )
    analyser = await video_analyser(session)
    detector = await face_detector_analyser(
        session, engine_inference.face_spec(engine_inference.FACE_CONFIDENCE)
    )
    await record_ledger(
        session,
        project,
        [
            entry
            for v in videos
            for entry in (
                LedgerEntry(v.photo_key, ANALYSER_KIND, analyser, 'pending'),
                LedgerEntry(v.photo_key, 'face_detector', detector, 'pending'),
            )
        ],
    )
    await forget_ledger(session, project, [v.photo_key for v in videos], 'face_grouping')


async def start(project: uuid.UUID, selection: LibrarySelection) -> JobRefWire:
    """Reset the selection's videos and start the analysis of the first.

    Raises:
        RequestRejectedError: no video in the selection, every chosen video already queued or being analysed
            (the videos waiting for analysis are queued by the dispatcher), or more than :data:`MAX_VIDEOS` (all 422).
    """
    async with async_session_factory()() as session, project_tx(session, project):
        scope = await photo_acts.selection_scope(session, project, selection)
        keys: list[int] = []
        async for chunk in query.resolve_selection(session, scope, selection):
            keys += chunk.photo_keys
            if len(keys) > MAX_VIDEOS * 4:
                break
        chosen = await reads.videos_among(session, project, keys)
        if not chosen:
            raise RequestRejectedError(
                422, {'error': 'no_video_to_analyse', 'message': NO_VIDEO_WORDS}
            )
        live = await reads.live_images(session, project)
        videos = [v for v in chosen if to_wire(v.image_id) not in live]
        if not videos:
            raise RequestRejectedError(
                422,
                {
                    'error': 'videos_already_queued',
                    'message': already_analysing_words(len(chosen)),
                },
            )
        if len(videos) > MAX_VIDEOS:
            raise RequestRejectedError(422, {'error': 'too_many_videos', 'limit': MAX_VIDEOS})
        await reset_to_pending(session, project, current_project().record.lock_key or 0, videos)
    first = videos[0]
    async with async_session_factory()() as session:
        started = await start_job(
            session,
            KIND,
            project,
            params={'image_id': to_wire(first.image_id), 'priority': 'fresh'},
            requested_by='api',
        )
    return JobRefWire(kind=KIND, kind_label=LABEL, id=str(started.job.id), label=LABEL)
