"""The job ``phone_upload_process``: analyse the uploads a phone handed over (plan
``docs/design/phone_async_ingest_plan.md`` sections 6.3, 6.4 and 6.7).

The hook that ends a phone's upload keeps the bytes, writes a ``phone_uploads`` row and answers at once. One drain per
library claims the due rows, a batch at a time (at most ``MAX_INGEST_CONCURRENCY``), and runs them:

* an original, a photo or a video, goes through :func:`~src.services.curation.uploaded_ingest.ingest_kept_files`, the
  ingest every upload takes (the frame engine decodes it once; K stage workers; at most three commit groups, each
  photo whole or not at all). The call waits while the models load (:func:`retry_while_models_load`), so a fresh
  install does not fail its first photos;
* a Live clip is read for its stream facts (the front's ``tracks``, retried while its slot pool is full) and recorded
  with them on the photo it belongs to; an edited render or a recipe is recorded on its photo.

No database session is open while the front or the engine is called. The row's fate is written by one separate
transaction after the batch (:func:`close_batch`), never inside a commit group of the ingest, so the ingest keeps its
own failure table and retry by photo. An engine that refuses the server's sign-in gives the batch back the same way
and fails the job ``engine_credentials_refused``; the tick starts the next drain. A crash between the two leaves the rows ``processing``; the next delivery gives
them back (one crash counted, the third fails the row ``processing_failed``) and runs them again, each alone, so one
photo that kills its batch does not take its neighbours with it, and the ingest finds the photo stored and answers
``duplicate``: exactly once in effect. A transient failure (the engine is down, the database is busy) holds the row
``pause_s`` seconds with a note and spends no attempt. Members wait in the table until their original is stored; closing the original releases them (a row lock on the original orders that against the
hook's member insert, ``phone_uploads.lock_original``).

Celery is late-ack with one message per job; the job runtime's fenced claim refuses a redelivery of a job whose lease is
alive (https://docs.celeryq.dev/en/stable/userguide/tasks.html, ``acks_late``), so a task that runs twice does the
same work once.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy.exc import OperationalError, TimeoutError as PoolTimeoutError

from src.clients.photo_path import KeptFile
from src.clients.photo_path_errors import PhotoPathError, PhotoPathUnavailableError
from src.config.project_context import current_project_key
from src.core.exceptions import EngineUnavailableError
from src.core.logging import get_logger
from src.db.repos import phone_uploads as uploads
from src.db.repos.library_files import NewPhotoFile
from src.db.repos.photos import photo_keys_by_image_id
from src.db.session import async_session_factory, project_tx
from src.domain import phone_processing, phone_words
from src.domain.client_names import CLIENT_NAME_KEY
from src.domain.gps_track import TRACKS_READER_VERSION
from src.domain.job_failure import EngineCredentialsRefusedError
from src.domain.video_codec import facts_of_streams
from src.domain.wire_ids import to_wire
from src.schemas.curation.internal_ingest import UploadedPhoto, UploadedRequest
from src.services.classes.registry import get_class_registry
from src.services.curation.ingest_helpers import MAX_INGEST_CONCURRENCY
from src.services.curation.uploaded_ingest import ingest_kept_files
from src.services.jobs.bound import bound_job_project
from src.services.library import after_photo_run
from src.services.library.metadata.bundles import (
    MotionMember,
    record_motion_members,
    record_photo_files,
)
from src.services.models.model_wait import (
    ModelsNotLoadableError,
    ModelsStillLoadingError,
    ModelWaitCancelledError,
    WaitReporter,
    retry_while_models_load,
)
from src.services.phone import upload_outcome
from src.services.phone.upload_tracks import tracks_when_a_slot_is_free
from src.tasks.runtime.context import Paused, Yield


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from src.services.curation.ingest import CurationIngestService
    from src.services.phone.upload_outcome import Outcome
    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

INGEST_CLIENT: Final = 'phone_ingest'
"""The name the task registers the ingest service factory under (``src/tasks/phone.py``)."""
SOURCE: Final = 'phone'
"""``photos.source`` of a photo a phone uploaded (``IMPORT_SOURCE_KINDS``)."""
BATCH: Final = MAX_INGEST_CONCURRENCY
"""Rows claimed at a time: the ingest runs this many photos at once in its stage workers."""
PROGRESS_CAP: Final = 100_000
"""The most rows the progress total counts ahead (a bound on the count, not on the work)."""
PROGRESS_STAGE: Final = 'processing'

_DB_BUSY = (OperationalError, PoolTimeoutError)


@dataclass(frozen=True)
class _Batch:
    """The claimed rows of one pass, split by what they need."""

    originals: list[uploads.UploadRow]
    members: list[uploads.UploadRow]


def _split(rows: Sequence[uploads.UploadRow]) -> _Batch:
    return _Batch(
        [r for r in rows if r.role == 'original'], [r for r in rows if r.role != 'original']
    )


def _request(project_key: int, rows: Sequence[uploads.UploadRow]) -> UploadedRequest:
    """The ingest request for kept originals. A row names no landing file any more (the hook moved it into the store),
    so the photo's landing key is the nominal one its content gives; only the kept key, size and hashes are read."""
    return UploadedRequest(
        project_key=project_key,
        source=SOURCE,
        photos=[
            UploadedPhoto(
                index=index,
                key=f'landing/{project_key}/{row.content_sha256.hex()}',
                identifier=row.local_ref or row.content_sha256.hex(),
                extension=row.extension,
                size=row.size_bytes,
                imohash=row.imohash,
                sha256=row.content_sha256.hex(),
            )
            for index, row in enumerate(rows)
        ],
    )


async def _ingest_originals(
    rows: Sequence[uploads.UploadRow],
    service: CurationIngestService,
    reporter: WaitReporter,
    *,
    done: int,
    total: int,
) -> list[Outcome]:
    """Ingest the kept originals in one call; every row gets an outcome. The call waits while the models load; an
    engine that stays unavailable holds every row up (the files are not at fault)."""
    request = _request(current_project_key(), rows)
    kept = [KeptFile(row.kept_key, row.size_bytes, created=False) for row in rows]
    metadata = [None if r.client_name is None else {CLIENT_NAME_KEY: r.client_name} for r in rows]

    async def factory() -> CurationIngestService:
        return service

    async def work() -> Any:
        return await ingest_kept_files(
            request,
            kept,
            registry=get_class_registry(),
            client_metadata_of=metadata,
            service_factory=factory,
        )

    try:
        batch = await retry_while_models_load(work, reporter, done=done, total=total)
    except ModelWaitCancelledError:
        return [upload_outcome.stopped(r) for r in rows]
    except EngineUnavailableError as exc:
        return [upload_outcome.engine_held(r, exc.stage_timeout) for r in rows]
    except ModelsStillLoadingError:
        return [
            upload_outcome.deferred(
                r, upload_outcome.ENGINE_UNAVAILABLE, phone_processing.ENGINE_STARTING_NOTE
            )
            for r in rows
        ]
    except ModelsNotLoadableError:
        return [upload_outcome.deferred(r, upload_outcome.ENGINE_UNAVAILABLE) for r in rows]
    return [
        upload_outcome.of_result(row, result)
        for row, result in zip(rows, batch.results, strict=True)
    ]


async def _original_photo_key(project: uuid.UUID, row: uploads.UploadRow) -> int | None:
    """The photo a member belongs to, ``None`` when the library no longer has it (erased meanwhile)."""
    if row.of_image_id is None:
        return None
    async with async_session_factory()() as session, project_tx(session, project):
        found = await photo_keys_by_image_id(session, project, [to_wire(row.of_image_id)])
    return found.get(to_wire(row.of_image_id))


async def _record_member(project: uuid.UUID, row: uploads.UploadRow) -> Outcome:
    """Record one member on its photo. The front's read of a clip and the database writes each have their own
    transaction, none open across the call to the front."""
    photo_key = await _original_photo_key(project, row)
    if photo_key is None:
        return upload_outcome.failed(
            row,
            phone_processing.ORIGINAL_UNKNOWN,
            phone_words.REFUSAL_WORDS['upload_original_unknown'],
        )
    project_key = current_project_key()
    if row.role == 'motion':
        try:
            read = await tracks_when_a_slot_is_free(row.kept_key, row.size_bytes)
        except PhotoPathUnavailableError:
            return upload_outcome.deferred(row, upload_outcome.BUSY)
        if isinstance(read, PhotoPathError):
            if read.busy:
                return upload_outcome.deferred(row, upload_outcome.BUSY)
            logger.warning('phone_upload_tracks_failed', kind=read.kind)
            return upload_outcome.failed(
                row,
                phone_processing.FORMAT_UNDETECTED,
                phone_words.UPLOAD_UNREADABLE_VIDEO_WORDS,
            )
        member = MotionMember(
            photo_key,
            row.kept_key,
            row.size_bytes,
            facts_of_streams(read.streams, row.size_bytes),
            TRACKS_READER_VERSION,
        )
        async with async_session_factory()() as session, project_tx(session, project):
            await record_motion_members(session, project, project_key, [member])
        return upload_outcome.stored(row)
    file = NewPhotoFile(photo_key, row.role, row.kept_key, row.size_bytes)
    async with async_session_factory()() as session, project_tx(session, project):
        await record_photo_files(session, project, project_key, [file])
    return upload_outcome.stored(row)


async def process_rows(
    project: uuid.UUID,
    rows: Sequence[uploads.UploadRow],
    service: CurationIngestService,
    reporter: WaitReporter,
    *,
    done: int = 0,
    total: int = 0,
) -> list[Outcome]:
    """Run the claimed rows and say what became of each (one outcome per row, in the order of ``rows``). No session
    is open while the engine or the front is called."""
    split = _split(rows)
    outcomes: dict[int, Outcome] = {}
    if split.originals:
        for outcome in await _ingest_originals(
            split.originals, service, reporter, done=done, total=total
        ):
            outcomes[outcome.upload_key] = outcome
    for member in split.members:
        try:
            outcomes[member.upload_key] = await _record_member(project, member)
        except _DB_BUSY:
            outcomes[member.upload_key] = upload_outcome.deferred(
                member, upload_outcome.DATABASE_BUSY
            )
    return [outcomes[row.upload_key] for row in rows]


async def close_batch(project: uuid.UUID, job_id: uuid.UUID, outcomes: Sequence[Outcome]) -> None:
    """Write the fate of a batch in one transaction, every write fenced by ``job_id`` (a drain that lost its rows
    matches none): the stored rows are deleted and the members that wait for those originals are released; the refused
    rows are kept with their code and the members of a refused original fail with it; the held-up rows wait their
    pause with their note."""
    stored = [o.upload_key for o in outcomes if o.kind == 'stored']
    failures = [(o.upload_key, o.code or '', o.message or '') for o in outcomes if o.kind == 'fail']
    held: dict[tuple[float, str | None, str | None], list[int]] = {}
    for o in outcomes:
        if o.kind == 'defer':
            held.setdefault((o.pause_s, o.code, o.message), []).append(o.upload_key)
    async with async_session_factory()() as session, project_tx(session, project):
        stored_ids = await uploads.finish_stored(session, project, job_id, stored)
        await uploads.release_members(session, project, stored_ids)
        refused_ids = await uploads.fail(session, project, job_id, failures)
        await uploads.fail_members_of(
            session,
            project,
            refused_ids,
            phone_processing.ORIGINAL_NOT_STORED,
            phone_processing.ORIGINAL_NOT_STORED_WORDS,
        )
        for (pause_s, code, message), keys in held.items():
            await uploads.defer(session, project, job_id, keys, pause_s, code, message)


async def _start_of_delivery(project: uuid.UUID) -> None:
    """Give back the rows an attempt that died left ``processing``; the members of an original that ran out of
    attempts fail with it."""
    async with async_session_factory()() as session, project_tx(session, project):
        reset = await uploads.reset_dead_claims(session, project)
        if reset.failed_originals:
            await uploads.fail_members_of(
                session,
                project,
                reset.failed_originals,
                phone_processing.ORIGINAL_NOT_STORED,
                phone_processing.ORIGINAL_NOT_STORED_WORDS,
            )
    if reset.requeued or reset.failed_originals:
        logger.warning(
            'phone_upload_claims_reset',
            requeued=reset.requeued,
            failed=len(reset.failed_originals),
        )


async def _claim(project: uuid.UUID, job_id: uuid.UUID) -> tuple[list[uploads.UploadRow], int]:
    """The next batch and the number of rows still to finish in the library (the progress total's tail)."""
    async with async_session_factory()() as session, project_tx(session, project):
        rows = await uploads.claim_due(session, project, job_id, BATCH)
        live = await uploads.live_count(session, project, PROGRESS_CAP) if rows else 0
    return rows, live


async def _has_due(project: uuid.UUID) -> bool:
    async with async_session_factory()() as session, project_tx(session, project):
        return await uploads.has_due(session, project)


async def run_job(ctx: JobContext) -> Any:
    """The handler of ``phone_upload_process``: claim and run batches until none is due.

    Stops at once on a cancel or a lost lease (the rows it holds are given back by the next delivery), returns
    :class:`~src.tasks.runtime.context.Paused` on a pause, and yields its slice (:class:`~src.tasks.runtime.context.Yield`)
    when ``slice_s`` has passed and work is left, so another library's drain gets the worker. Rows held up into the
    future are the tick's (``op.periodic.phone_upload_drain``), not slept for here.
    """
    async with bound_job_project(ctx) as project:
        await _start_of_delivery(project)
        service: CurationIngestService | None = None
        done = 0
        while True:
            if ctx.cancelled():
                return {'processed': done, 'stopped': True}
            if ctx.paused():
                return Paused()
            if ctx.slice_due() and await _has_due(project):
                return Yield()
            rows, live = await _claim(project, ctx.job_id)
            if not rows:
                await after_photo_run.start_follow_ups(project, ctx.job_id)
                return {'processed': done}
            total = done + live
            await ctx.progress(done, total, PROGRESS_STAGE)
            if service is None:
                service = await (await ctx.client(INGEST_CLIENT)).service()
            try:
                outcomes = await process_rows(project, rows, service, ctx, done=done, total=total)
            except EngineCredentialsRefusedError:
                # Given back before the job fails: a row left ``processing`` counts as a crash.
                held = [upload_outcome.sign_in_refused(r) for r in rows]
                await close_batch(project, ctx.job_id, held)
                raise
            if ctx.lost():
                return {'processed': done, 'stopped': True}
            await close_batch(project, ctx.job_id, outcomes)
            done += len(rows)
