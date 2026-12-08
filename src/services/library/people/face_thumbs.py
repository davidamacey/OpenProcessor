"""The face thumbnail job (``library_face_thumbs``): the tile of every face a screen shows, cut before anyone looks.

A face tile is the engine's crop of the face's box (:func:`~src.services.library.people.faces.face_cut`),
written under a store key of the box and size. The route cuts a missing one on its first request, which a
person pays at 0.6 s a tile on a loaded host; this job writes them ahead, so a first view is a read of a
stored file. It cuts the faces a person holds and the faces the review band asks about
(:data:`~src.db.repos.face_cut_reads.SHOWN_STATES`), in key order, a page of faces at a time, and calls the
engine once per photo for all of that photo's faces (it decodes the original once per call). The store is the
marker of a cut tile: one read of it per page names the photos that have a face left to cut, and only those
are fingerprinted (one front call per page, for the photos whose row holds no content) and sent to the
engine, so the job is safe to run again at any time: that is also how a library that had faces before the
job existed is filled (:func:`start_on_tick`).

The job holds one engine pool for the whole run (the runtime opens it for the job's event loop and closes it
with the job; :func:`~src.app.resources.job_frame_engine_pool` hands it to the derived-file readers), where a
reader with no pool opens and closes one for every photo. It is sliced (``slice_s`` of its kind): after the
slice it saves its cursor (the last face key and the counts) and returns :class:`Yield`, so it goes back to
the end of the library queue and another project's job gets its turn; a pause does the same and is resumed
from the cursor.

It starts after a grouping run and after an assignment that placed faces (:func:`start_after_job`), and on
the assignment tick for a library that never finished a run. A locked photo is never cut (the read leaves
it out). A photo that cannot be cut (gone, changed, refused) is counted and skipped, the rest go on; a busy
engine is waited for a bounded number of tries (tenacity, https://tenacity.readthedocs.io/en/stable/) and
then fails the job, which the next start repeats from where the store stands.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy.exc import SQLAlchemyError
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt, wait_fixed

from src.app.resources import job_frame_engine_pool
from src.core.exceptions import RequestRejectedError
from src.core.logging import get_logger
from src.db.repos import face_cut_reads as reads, library_people_reads as reads_people, person_faces
from src.db.session import async_session_factory, project_tx
from src.domain.wire_ids import to_uuid
from src.services.curation.derived_files import (
    RETRY_AFTER_SECONDS,
    CropCut,
    DerivedBusyError,
    DerivedPhoto,
    DerivedRenderError,
    crop_store_keys,
    missing_cuts,
    photos_with_content,
)
from src.services.curation.image_serving import derived_photo
from src.services.jobs.bound import bound_job_project
from src.services.library.people import face_switch
from src.services.library.people.faces import face_cut, face_source
from src.services.periodic.runner import start_job_or_busy
from src.tasks.runtime.context import Paused, Yield


if TYPE_CHECKING:
    import uuid
    from collections.abc import Awaitable, Callable, Sequence

    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

KIND: Final = 'library_face_thumbs'
ENGINE_CLIENT: Final = 'frame_engine'
REQUESTER: Final = 'library-face-thumbs'
PAGE_FACES: Final = 500
"""Faces read and cut per round: a transaction is never open while the engine works."""
BUSY_ATTEMPTS: Final = 6
"""Tries at a busy engine, ``RETRY_AFTER_SECONDS`` apart."""
RETRY_S: Final = 3600
"""A start from the tick is not repeated for this long, so a failing run is not retried every tick."""


@dataclass
class Counts:
    """What a round did: faces cut (or found cut), photos asked, faces left for the route to cut on demand."""

    faces: int = 0
    photos: int = 0
    skipped: int = 0

    def add(self, other: Counts) -> None:
        self.faces += other.faces
        self.photos += other.photos
        self.skipped += other.skipped


async def _patiently[T](call: Callable[[], Awaitable[T]]) -> T:
    """``call``, tried again while the engine or the photo front is busy, a bounded number of times."""
    async for attempt in AsyncRetrying(
        retry=retry_if_exception_type(DerivedBusyError),
        wait=wait_fixed(RETRY_AFTER_SECONDS),
        stop=stop_after_attempt(BUSY_ATTEMPTS),
        reraise=True,
    ):
        with attempt:
            return await call()
    raise AssertionError('unreachable')  # pragma: no cover - AsyncRetrying always yields


def _groups(cuts: Sequence[reads.FaceCut]) -> dict[tuple[str, str | None], list[reads.FaceCut]]:
    """The faces of each picture they are cut from, in the order the faces came. A still's faces share
    their photo; a video's face is cut from the still of its own frame."""
    out: dict[tuple[str, str | None], list[reads.FaceCut]] = {}
    for cut in cuts:
        out.setdefault((cut.photo.image_id, cut.still_key), []).append(cut)
    return out


@dataclass(frozen=True)
class _Picture:
    """The faces of one picture, the picture and the cuts of the faces."""

    faces: list[reads.FaceCut]
    photo: DerivedPhoto
    cuts: list[CropCut]


def _skip(picture: _Picture, exc: Exception) -> None:
    logger.warning(
        'face_thumbs_photo_skipped',
        image_id=picture.faces[0].photo.image_id,
        faces=len(picture.faces),
        error_type=type(exc).__name__,
        error=str(exc),
    )


def _pictures(cuts: Sequence[reads.FaceCut]) -> tuple[list[_Picture], int]:
    """The pictures of ``cuts`` and the number of faces whose picture is refused (a video face with no kept
    still, a file that no root reaches)."""
    pictures: list[_Picture] = []
    refused = 0
    for group in _groups(cuts).values():
        first = group[0]
        try:
            photo = face_source(derived_photo(first.photo), _for_source(first))
        except RequestRejectedError:
            refused += len(group)
            continue
        pictures.append(_Picture(group, photo, [face_cut(c.bbox) for c in group]))
    return pictures, refused


async def cut_faces(cuts: Sequence[reads.FaceCut]) -> Counts:
    """Have the engine write the tile of every face in ``cuts``: one call per photo that has a tile left.

    Raises:
        DerivedBusyError: the engine or the photo front stayed busy for every try.
    """
    pictures, refused = _pictures(cuts)
    done = Counts(skipped=refused)
    absent = await missing_cuts([(p.photo, p.cuts) for p in pictures])
    todo: list[_Picture] = []
    for picture, missing in zip(pictures, absent, strict=True):
        if missing:
            todo.append(picture)
        else:
            done.faces += len(picture.faces)
            done.photos += 1
    sources = await _patiently(lambda: photos_with_content([p.photo for p in todo])) if todo else []
    for picture, source in zip(todo, sources, strict=True):
        if isinstance(source, Exception):
            _skip(picture, source)
            done.skipped += len(picture.faces)
            continue
        try:
            await _patiently(partial(crop_store_keys, source, picture.cuts))
        except (FileNotFoundError, ValueError, DerivedRenderError) as exc:
            _skip(picture, exc)
            done.skipped += len(picture.faces)
            continue
        done.faces += len(picture.faces)
        done.photos += 1
    return done


def _for_source(cut: reads.FaceCut) -> reads_people.FaceForCrop:
    """The face as the route's source rule reads it (only the kept still matters to it)."""
    return reads_people.FaceForCrop(
        cut.face_key,
        cut.bbox,
        to_uuid(cut.photo.image_id),
        cut.photo.width,
        cut.photo.height,
        cut.still_key,
    )


def _saved(ctx: JobContext) -> tuple[int, Counts]:
    """The cursor the earlier delivery of this run saved: the last face key and the counts so far."""
    saved: dict[str, Any] = dict(ctx.resume_from or {})
    return int(saved.get('after', 0)), Counts(**saved.get('counts', {}))


async def run_job(ctx: JobContext) -> Yield | Paused | dict[str, int]:
    """``library_face_thumbs``: cut the tiles of the bound library's shown faces, a page at a time, until
    none is left or the job is cancelled. ``face_key_max`` is the last face read.

    The last face key and the counts are checkpointed after each page. After the kind's ``slice_s`` the job
    returns :class:`Yield` (it is queued behind other projects' jobs and goes on from the cursor); a pause
    request returns :class:`Paused`.
    """
    after, total = _saved(ctx)
    async with bound_job_project(ctx) as project:
        if not face_switch.faces_on(await face_switch.library_values(project)):
            return {'faces': 0, 'photos': 0, 'skipped': 0, 'face_key_max': 0}
        with job_frame_engine_pool(await ctx.client(ENGINE_CLIENT)):
            while not ctx.cancelled():
                if ctx.paused():
                    return Paused()
                async with ctx.session() as session:
                    page = await reads.faces_to_cut(session, project, after=after, limit=PAGE_FACES)
                if not page:
                    break
                total.add(await cut_faces(page))
                after = page[-1].face_key
                await ctx.checkpoint({'after': after, 'counts': asdict(total)})
                await ctx.progress(
                    total.faces + total.skipped, None, 'cut', {'photos': total.photos}
                )
                if ctx.slice_due():
                    return Yield()
    return {**asdict(total), 'face_key_max': after}


async def start_after_job(project_id: uuid.UUID, parent_job_id: uuid.UUID) -> bool:
    """Start the job after the grouping run or assignment ``parent_job_id`` placed faces; ``False`` when
    one is live (it reads every face above its last key, and the next placing job asks again). A start that
    fails does not fail the finished job: the tick starts the job again for a library that never finished
    one, and the next placing job for the rest."""
    try:
        return await start_job_or_busy(
            project_id,
            KIND,
            f'{KIND}:after:{parent_job_id}',
            requested_by=REQUESTER,
            parent_job_id=parent_job_id,
        )
    except (RequestRejectedError, SQLAlchemyError, OSError) as exc:
        logger.warning('face_thumbs_not_started', run=str(parent_job_id), error=str(exc))
        return False


async def start_on_tick(project_id: uuid.UUID, slug: str, now: float) -> bool:
    """Start the job for a library with faces that never finished one (a library from before the job:
    the backfill); ``True`` when started. The key carries the hour, so a failing run is not asked for
    again every tick."""
    if not face_switch.faces_on(await face_switch.library_values(project_id)):
        return False
    async with async_session_factory()() as session, project_tx(session, project_id):
        if await person_faces.last_full_run_mark(session, project_id, KIND) is not None:
            return False
        if await person_faces.count_faces(session, project_id, cap=1) == 0:
            return False
    return await start_job_or_busy(
        project_id, KIND, f'{KIND}:backfill:{slug}:{int(now // RETRY_S)}', requested_by=REQUESTER
    )
