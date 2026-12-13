"""The clock of each camera body: the list, the edit with its undo, the reference pair and the job that applies it.

A body's clock is a list of segments in ``camera_clocks`` (:mod:`src.db.repos.camera_clocks`). The fold
(:func:`src.domain.fold_photo.fold_photo`) reads them under each photo's own claims, so a photo imported later gets its
body's clock and a person's time for one photo is never moved. An edit writes one ``camera_clock`` operation (the
segments before and after, the digest-free key of the body) and, in the same transaction, the job
``library_camera_clock_apply``. The job refolds the photos of the body in chunks of 500 by key, opens the events ledger
of every photo whose time moved, runs the time-based stack passes on them, and starts the events job so the events
are cut again. A stack a move made false is not taken apart by the job: the next full run regroups it. The files are
never written. The key of a body, which holds a serial, is kept in the operation and read by the job from there; it is
in no log line, no job parameter and no answer (the wire names a body by its digest).
"""

from __future__ import annotations

import datetime as dt
import re
import uuid
from typing import TYPE_CHECKING, Any, Final

import structlog

from src.db.repos import camera_clocks as repo
from src.db.repos.analysers import forget_ledger
from src.db.repos.photo_state import store_photo_states
from src.db.repos.records import (
    get_label_operation,
    lock_label_operation_status,
    save_label_operation,
)
from src.db.session import async_session_factory, project_tx
from src.domain import camera_clock as clock
from src.domain.capture_metadata import serial_suffix
from src.domain.library_operations import CAMERA_CLOCK, OPERATION_SENTENCES
from src.domain.wire_ids import parse_wire, to_wire
from src.schemas.curation.library_cameras import (
    Camera,
    CameraClockEdit,
    CameraClockResult,
    Cameras,
    ClockFromPair,
    ClockPairRequest,
    ShownSegment,
)
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.jobs.bound import bound_job_project
from src.services.jobs.service import Outbox, start_job
from src.services.library import stack_chain
from src.services.library.events import LEDGER_KIND as EVENTS_LEDGER
from src.services.periodic.runner import start_job_or_busy
from src.services.record.human import LIBRARY_WRITER, open_operation
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.tasks.runtime.context import JobContext

log = structlog.get_logger(__name__)

JOB_KIND: Final = 'library_camera_clock_apply'
REQUESTER: Final = 'library-camera-clock'
CHUNK: Final = 500
_SORT_ID: Final = 'library_cameras'
_DIGEST: Final = re.compile(r'[0-9a-f]{32}')


def _name(body: repo.Body) -> tuple[str, str | None]:
    suffix = serial_suffix(body.serial)
    return clock.body_name(clock.label_of(body.make, body.model), suffix), suffix


def _shown(segment: clock.Segment) -> ShownSegment:
    return ShownSegment(
        raw_from=None if segment.raw_from is None else segment.raw_from.isoformat(),
        raw_to=None if segment.raw_to is None else segment.raw_to.isoformat(),
        offset_seconds=segment.offset_seconds,
        words=clock.segment_words(segment),
    )


def _camera(body: repo.Body, segments: Sequence[clock.Segment], revision: int) -> Camera:
    name, suffix = _name(body)
    return Camera(
        camera_id=str(uuid.UUID(hex=body.digest)),
        name=name,
        serial_suffix=suffix,
        segments=[_shown(s) for s in segments],
        revision=revision,
    )


def _after(cursor: str | None) -> str:
    if cursor is None:
        return ''
    values = decode_cursor(cursor, sort_id=_SORT_ID)
    if len(values) != 1 or not isinstance(values[0], str) or not _DIGEST.fullmatch(values[0]):
        msg = 'cursor is not one the cameras list served'
        raise CursorError(msg)
    return values[0]


def _not_found(camera_id: uuid.UUID | str) -> Any:
    return rejection(404, 'not_found', f'no camera {camera_id} in this library')


async def list_cameras(
    session: AsyncSession, project: uuid.UUID, *, cursor: str | None, limit: int
) -> Cameras:
    """One page of the camera bodies the library's photos name, by digest (a loose scan of the digest index, no photo
    count), each with its clock; the page is served by name.

    Raises:
        CursorError: the cursor is garbage or belongs to another list (400).
    """
    after = _after(cursor)
    async with project_tx(session, project):
        found = await repo.bodies_after(session, project, after, limit + 1)
        page = found[:limit]
        clocks = await repo.clocks_for_keys(session, project, [b.key for b in page])
    cameras = sorted(
        (_camera(b, clocks[b.key].segments, clocks[b.key].revision) for b in page),
        key=lambda c: (c.name, c.camera_id),
    )
    more = len(found) > limit
    return Cameras(
        cameras=cameras,
        next_cursor=encode_cursor(_SORT_ID, [page[-1].digest]) if more else None,
    )


def _params(
    body: repo.Body,
    key: str,
    before: Sequence[clock.Segment],
    after: Sequence[clock.Segment],
    n_photos: int,
) -> dict[str, Any]:
    suffix = serial_suffix(body.serial)
    return {
        'n_photos': n_photos,
        'camera_key': key,
        'camera': clock.label_of(body.make, body.model),
        'serial_suffix': suffix,
        'before': [s.as_json() for s in before],
        'after': [s.as_json() for s in after],
    }


async def put_clock(
    session: AsyncSession, project: uuid.UUID, camera_id: uuid.UUID, edit: CameraClockEdit
) -> CameraClockResult:
    """``PUT {L}/cameras/{camera_id}/clock``: the whole clock of a body. A dry run counts what it would move and
    writes nothing; otherwise one ``camera_clock`` operation and the job that applies it are written in one
    transaction (the job is sent once it has committed).

    Raises:
        RequestRejectedError: 404 for a body no photo of the library names; 422 for an offset out of bounds or ranges
            that overlap; 409 ``revision_conflict`` when the clock changed since it was read.
    """
    segments = [clock.Segment(s.raw_from, s.raw_to, s.offset_seconds) for s in edit.segments]
    try:
        clock.check_segments(segments)
    except clock.SegmentsError as exc:
        raise rejection(422, 'validation_failed', str(exc)) from exc
    outbox = Outbox()
    async with project_tx(session, project):
        if not edit.dry_run:
            await repo.lock_clocks(session, project)
        body = await repo.body_of(session, project, to_wire(camera_id))
        if body is None:
            raise _not_found(camera_id)
        key = body.key
        current = (await repo.clocks_for_keys(session, project, [key]))[key]
        n_photos = await repo.photo_count(session, project, body.digest)
        own = await repo.own_time_count(session, project, body.digest)
        params = _params(body, key, current.segments, segments, n_photos)
        sentence = OPERATION_SENTENCES[CAMERA_CLOCK](params)
        reach = clock.reach_words(n_photos, own)
        if edit.dry_run or tuple(segments) == current.segments:
            return CameraClockResult(
                dry_run=edit.dry_run,
                camera=_camera(body, segments, current.revision),
                n_photos=n_photos,
                own_time_photos=own,
                reach=reach,
                sentence=sentence,
                op_id=None,
                job_id=None,
            )
        if current.revision != edit.expected_revision:
            raise rejection(
                409,
                'revision_conflict',
                'the clock of this camera changed since you loaded it',
                current_revision=current.revision,
            )
        op_id = await open_operation(
            session, project, kind=CAMERA_CLOCK, created_by=LIBRARY_WRITER, params=params
        )
        await repo.replace_segments(session, project, key, segments, created_by=LIBRARY_WRITER)
        written = (await repo.clocks_for_keys(session, project, [key]))[key]
        params['revision'] = written.revision
        await save_label_operation(session, project, op_id, status='written', params=params)
        started = await start_job(
            session,
            JOB_KIND,
            project,
            params={'op_id': str(op_id)},
            requested_by=REQUESTER,
            outbox=outbox,
        )
    await outbox.send(session, project)
    return CameraClockResult(
        dry_run=False,
        camera=_camera(body, segments, written.revision),
        n_photos=n_photos,
        own_time_photos=own,
        reach=reach,
        sentence=sentence,
        op_id=str(op_id),
        job_id=str(started.job.id),
    )


async def undo_clock(
    session: AsyncSession, project: uuid.UUID, op_id: uuid.UUID, params: Mapping[str, Any]
) -> int:
    """Undo a ``camera_clock`` operation: the segments from before are written back, the operation is marked undone and
    the job that applies them is started in the same transaction. The photos the clock reaches.

    Raises:
        RequestRejectedError: 409 ``already_undone`` when a request undid it first (the status is read again under
            the lock); 409 ``revision_conflict`` when the body's clock was changed again since, because putting
            the older segments back would drop that change (undo the later one first).
    """
    outbox = Outbox()
    async with project_tx(session, project):
        await repo.lock_clocks(session, project)
        if await lock_label_operation_status(session, project, op_id) != 'written':
            raise rejection(409, 'already_undone', f'{op_id} was already undone')
        key = str(params['camera_key'])
        current = (await repo.clocks_for_keys(session, project, [key]))[key]
        if current.revision != int(params['revision']):
            raise rejection(
                409,
                'revision_conflict',
                'the clock of this camera was changed again since; undo that change first',
                current_revision=current.revision,
            )
        await repo.replace_segments(
            session,
            project,
            key,
            [clock.Segment.from_json(s) for s in params['before']],
            created_by=LIBRARY_WRITER,
        )
        await save_label_operation(
            session,
            project,
            op_id,
            status='undone',
            params=params,
            undone_at=dt.datetime.now(dt.UTC),
        )
        await start_job(
            session,
            JOB_KIND,
            project,
            params={'op_id': str(op_id)},
            requested_by=REQUESTER,
            outbox=outbox,
        )
    await outbox.send(session, project)
    return int(params['n_photos'])


async def clock_from_pair(
    session: AsyncSession, project: uuid.UUID, pair: ClockPairRequest
) -> ClockFromPair:
    """``POST {L}/cameras/clock_from_pair``: the offset that makes the body of ``image_id`` agree with the reference
    photo taken at the same moment. The reference's time is the one it shows now; the other's is the time its file
    said, because the clock moves the raw time. Nothing is written.

    Raises:
        RequestRejectedError: 404 for a photo the library does not show; 422 when a photo has no capture time or no known
            camera, when both are of one body, or when the offset is out of bounds.
    """
    ids = (parse_wire(pair.reference_image_id), parse_wire(pair.image_id))
    if ids[0] is None or ids[1] is None:
        raise _not_found(pair.image_id)
    async with project_tx(session, project):
        reference = await repo.photo_times(session, project, ids[0])
        other = await repo.photo_times(session, project, ids[1])
    if reference is None or other is None:
        raise _not_found(pair.image_id)
    keys = (
        clock.camera_key_of(reference.serial, reference.make, reference.model),
        clock.camera_key_of(other.serial, other.make, other.model),
    )
    if keys[1] is None or keys[0] is None:
        raise rejection(422, 'validation_failed', 'a photo of the pair names no camera')
    if keys[0] == keys[1]:
        raise rejection(422, 'validation_failed', 'both photos are from the same camera')
    if reference.taken is None or other.raw_taken is None:
        raise rejection(422, 'validation_failed', 'a photo of the pair has no capture time')
    seconds = clock.suggested_offset_seconds(reference.taken, other.raw_taken)
    if abs(seconds) > clock.MAX_OFFSET_SECONDS:
        raise rejection(422, 'validation_failed', 'the two photos are more than a year apart')
    label = clock.label_of(other.make, other.model)
    sentence = (
        f'The clock of {label} already agrees with the reference.'
        if seconds == 0
        else f'The clock of {label} is {clock.offset_words(-seconds).replace("later", "ahead").replace("earlier", "behind")}.'
    )
    return ClockFromPair(
        camera_id=str(clock.camera_id_of(keys[1])),
        offset_seconds=seconds,
        words=clock.offset_words(seconds),
        sentence=sentence,
    )


async def _chunk(project: uuid.UUID, digest: str, after: int) -> tuple[list[int], list[int]]:
    """Refold the next chunk of the body's photos, open the events ledger of those whose time moved, and answer the keys
    of the chunk and of the moved ones, in one transaction."""
    async with async_session_factory()() as session, project_tx(session, project):
        keys = await repo.photo_keys_after(session, project, digest, after, CHUNK)
        if not keys:
            return [], []
        before = await repo.taken_of(session, keys)
        await store_photo_states(session, project, keys)
        now = await repo.taken_of(session, keys)
        moved = [k for k in keys if before.get(k) != now.get(k)]
        await forget_ledger(session, project, moved, EVENTS_LEDGER)
    return keys, moved


async def run_apply_job(ctx: JobContext) -> dict[str, Any]:
    """The body of job ``library_camera_clock_apply``: every photo of the body of the named operation is refolded
    under the clocks as they stand now (so it is the same job for an edit and for its undo), a chunk of 500 at a
    time by key with a checkpoint after each. The events ledger of the photos whose time moved is opened and the
    stack passes run on them; the events job then cuts the events again. A kill resumes after the last chunk, and a
    chunk refolded twice changes nothing."""
    op_id = uuid.UUID(str(ctx.params['op_id']))
    async with bound_job_project(ctx) as project:
        async with async_session_factory()() as session, project_tx(session, project):
            operation = await get_label_operation(session, project, op_id)
        if operation is None:
            msg = f'job {ctx.job_id}: no operation {op_id}'
            raise ValueError(msg)
        digest = clock.digest_of(str(operation.params['camera_key']))
        saved = ctx.resume_from or {}
        after, refolded, moved_total = (int(saved.get(k, 0)) for k in ('after', 'photos', 'moved'))
        while not ctx.cancelled():
            keys, moved = await _chunk(project, digest, after)
            if not keys:
                break
            if moved:
                await stack_chain.after_time_change(project, moved)
            after, refolded, moved_total = keys[-1], refolded + len(keys), moved_total + len(moved)
            await ctx.checkpoint({'after': after, 'photos': refolded, 'moved': moved_total})
            await ctx.progress(refolded, None, None, {'photos': refolded, 'moved': moved_total})
        else:
            return {'cancelled': True, 'photos': refolded, 'moved': moved_total}
        if moved_total:
            await start_job_or_busy(
                project,
                'library_events_build',
                f'camera_clock_events:{ctx.job_id}',
                params={'scope': 'incremental'},
                requested_by=REQUESTER,
                parent_job_id=ctx.job_id,
            )
        log.info('camera_clock_applied', photos=refolded, moved=moved_total)
    return {'photos': refolded, 'moved': moved_total}
