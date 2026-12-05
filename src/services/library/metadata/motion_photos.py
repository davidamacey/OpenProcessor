"""The video inside an Android motion photo becomes the photo's motion file: the job ``library_motion_photos``.

The front reads each photo's container directory with ExifTool, checks the range against the file and
only then keeps the clip in the photo's derived folder (``native/op_media/src/motion_photo.rs``; the
Android format is https://developer.android.com/media/platform/motion-photo-format). A kept clip is
recorded as the photo's ``motion`` member file, so it is served by the route of Apple Live photos'
clips. Every answer is recorded in the analysis ledger (kind ``motion_photo``): ``done`` for a clip
kept, a photo that is not a motion photo, or a refusal (the reason holds the code the detail serves as a
sentence); ``failed`` for a file the front could not read, which the next run asks again. The work list
is the ledger's: the photos with no ``done`` row, a page at a time, so the job after each photo run
reads only the new photos and a backfill is the same job. One job at a time per library.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.clients import photo_path
from src.clients.photo_path_errors import PhotoPathError
from src.db.repos.analysers import (
    LedgerEntry,
    get_or_create_analyser,
    photos_needing,
    record_ledger,
)
from src.db.repos.photos import load_photos
from src.db.repos.projects import get_by_id
from src.db.session import async_session_factory, project_tx
from src.domain.gps_track import TRACKS_READER_VERSION
from src.domain.motion_photo import LEDGER_KIND, MOTION_CLIP_MAX_BYTES, NOT_MOTION, REFUSAL_CODES
from src.domain.video_codec import facts_of_streams
from src.services.jobs.bound import bound_job_project
from src.services.library.metadata.bundles import MotionMember, record_motion_members
from src.services.periodic.runner import start_job_or_busy
from src.tasks.runtime.context import JobContext, JobResult, Paused


if TYPE_CHECKING:
    import uuid

KIND = 'library_motion_photos'
REQUESTER = 'library_motion_photos'
PAGE = 100
"""Photos per call: the front keeps each clip in memory (at most the cap) while it writes it."""
ANALYSER = ('motion_photo', '3')
"""Version 2 strips the camera's location from every kept clip; a new version reopens the work list, so clips kept
by version 1 (with their location) are taken out again. Version 3 takes out again the clips version 2 refused
``location_remains`` when ExifTool had no place tag to remove from them (it answered "copied", not "created", and the
front read that as a failure): 31 of 32 good motion photos of the ch14 gate library stayed refused after the fix."""


@dataclass
class Tally:
    photos: int = 0
    kept: int = 0
    refused: int = 0
    unreadable: int = 0

    def wire(self) -> dict[str, int]:
        return dict(self.__dict__)


async def _analyser(project: uuid.UUID) -> int:
    async with async_session_factory()() as session, project_tx(session, project):
        return await get_or_create_analyser(
            session,
            kind='capture_parser',
            name=ANALYSER[0],
            version=ANALYSER[1],
            params={'max_bytes': MOTION_CLIP_MAX_BYTES},
        )


async def run_page(
    project: uuid.UUID, project_key: int, analyser: int, after: int
) -> tuple[int, Tally] | None:
    """One page of the work list above ``after``: ``(the last photo key, its tally)``, or ``None``
    when nothing is left."""
    async with async_session_factory()() as session, project_tx(session, project):
        keys = await photos_needing(
            session,
            project,
            kind=LEDGER_KIND,
            analyser_id=analyser,
            after_photo_key=after,
            limit=PAGE,
        )
        photos = await load_photos(session, project, keys)
    if not photos:
        return None
    items = [photo_path.MotionItem(key=p.storage_key, image_id=p.image_id) for p in photos]
    answers = await photo_path.get_photo_path_client().motion_photos(
        project_key, items, max_bytes=MOTION_CLIP_MAX_BYTES
    )
    tally = Tally(photos=len(photos))
    ledger: list[LedgerEntry] = []
    members: list[MotionMember] = []
    for photo, answer in zip(photos, answers, strict=True):
        if isinstance(answer, PhotoPathError):
            tally.unreadable += 1
            ledger.append(
                LedgerEntry(photo.photo_key, LEDGER_KIND, analyser, 'failed', answer.kind)
            )
        elif answer.destination is not None:
            # the clip's stream facts are read here, outside the transaction, so its playback plan needs no
            # ExifTool call per request; a clip that does not read is not recorded and asked for again
            read = await photo_path.get_photo_path_client().tracks(
                answer.destination, answer.size or 0
            )
            if isinstance(read, PhotoPathError):
                tally.unreadable += 1
                ledger.append(
                    LedgerEntry(photo.photo_key, LEDGER_KIND, analyser, 'failed', read.kind)
                )
                continue
            tally.kept += 1
            members.append(
                MotionMember(
                    photo.photo_key,
                    answer.destination,
                    answer.size or 0,
                    facts_of_streams(read.streams, answer.size or 0),
                    TRACKS_READER_VERSION,
                )
            )
            ledger.append(LedgerEntry(photo.photo_key, LEDGER_KIND, analyser, 'done'))
        elif answer.reason == NOT_MOTION or answer.reason in REFUSAL_CODES:
            tally.refused += answer.reason != NOT_MOTION
            ledger.append(
                LedgerEntry(photo.photo_key, LEDGER_KIND, analyser, 'done', answer.reason)
            )
        else:
            tally.unreadable += 1
            ledger.append(
                LedgerEntry(photo.photo_key, LEDGER_KIND, analyser, 'failed', 'unknown_reason')
            )
    async with async_session_factory()() as session, project_tx(session, project):
        await record_motion_members(session, project, project_key, members)
        await record_ledger(session, project, ledger)
    return photos[-1].photo_key, tally


async def run_job(ctx: JobContext) -> JobResult | Paused:
    """``library_motion_photos``: walk the work list a page at a time; a kill resumes from the last page."""
    async with bound_job_project(ctx) as project:
        async with ctx.session() as session:
            record = await get_by_id(session, project)
        if record is None:
            msg = f'project {project} is gone'
            raise LookupError(msg)
        analyser = await _analyser(project)
        saved = ctx.resume_from or {}
        mark = int(saved.get('mark', 0))
        total = Tally(**{k: int(saved.get(k, 0)) for k in Tally.__dataclass_fields__})
        while True:
            if ctx.cancelled():
                return JobResult({'cancelled': True, 'mark': mark, **total.wire()})
            if ctx.paused():
                return Paused()
            page = await run_page(project, record.lock_key, analyser, mark)
            if page is None:
                break
            mark, tally = page
            for name, value in tally.wire().items():
                setattr(total, name, getattr(total, name) + value)
            await ctx.checkpoint({'mark': mark, **total.wire()})
            await ctx.progress(total.photos, None, None, total.wire())
    return JobResult({'mark': mark, **total.wire()}, with_errors=total.unreadable > 0)


async def start_after_run(project_id: uuid.UUID, run_id: uuid.UUID) -> bool:
    """Start the job after the photo run ``run_id`` ended; ``True`` when one was started. Refused with
    ``job_busy`` while one runs: it walks the work list, so nothing is lost."""
    return await start_job_or_busy(
        project_id, KIND, f'{KIND}:run:{run_id}', requested_by=REQUESTER, parent_job_id=run_id
    )


async def start_on_tick(project_id: uuid.UUID, slug: str, slot: int) -> bool:
    """Start the job on the hourly source-scan tick; ``True`` when one was started. The work list is the
    ledger's, so a library whose photos came before a change of the analyser (or whose last run left some
    ``failed``) is read again without a new photo run, and an empty list ends the job at once."""
    return await start_job_or_busy(project_id, KIND, f'{KIND}:{slug}:{slot}')
