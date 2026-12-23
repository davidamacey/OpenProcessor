"""The uploads a phone has handed over and the server has not finished: the only module that writes ``phone_uploads``
(plan ``docs/design/phone_async_ingest_plan.md`` section 5.2).

Every function takes a session already inside ``project_tx`` and never commits; reads go by set (``= ANY``), never one
query per row. Each statement is a module constant, so the plan test (``tests/db/test_phone_uploads_plans.py``, as the
application role) explains the very text the code sends. The statements and the index each uses:

* Q1 :data:`INSERT_SQL`: the accepted upload by its content key ``uq_phone_uploads_content``. The conflict arm does
  nothing, so a repeat (a lost answer, a second device, a redelivery) reads the first row.
* Q2 :data:`LOCK_ORIGINAL_SQL` and :data:`LIVE_ORIGIN_IDS_SQL`: an original by its answered id,
  ``uq_phone_uploads_original_id``.
* Q3 :data:`CLAIM_SQL` and :data:`HAS_DUE_SQL`: the due ``queued`` rows, ``ix_phone_uploads_due``.
* Q4 :data:`RELEASE_MEMBERS_SQL` and :data:`FAIL_MEMBERS_SQL`: the ``waiting`` members of an original,
  ``ix_phone_uploads_waiting``.
* Q5 :data:`DEVICE_COUNTS_SQL`, :data:`DEVICE_NOTES_SQL` and :data:`DELETE_FAILED_OF_DEVICE_SQL`: a page of devices,
  ``ix_phone_uploads_device``; also :data:`RETRY_GIVEN_UP_SQL` and :data:`MEMBERS_WAIT_AGAIN_SQL`, the library's few
  ``failed`` rows.
* Q6 :data:`LIVE_COUNT_SQL`: the library's live count up to a cap, ``ix_phone_uploads_device``.
* Q7 :data:`BY_CONTENT_SQL`: verify by SHA-256, ``uq_phone_uploads_content``.
* Q8 :data:`RESET_DEAD_SQL` and :data:`HAS_OPEN_SQL`: the ``processing`` rows of a drain that died,
  ``ix_phone_uploads_processing``.

PostgreSQL 18 ``INSERT ... ON CONFLICT`` (https://www.postgresql.org/docs/18/sql-insert.html#SQL-ON-CONFLICT), the
locking clause ``FOR UPDATE ... SKIP LOCKED`` and ``FOR SHARE``
(https://www.postgresql.org/docs/18/sql-select.html#SQL-FOR-UPDATE-SHARE), savepoints
(https://www.postgresql.org/docs/18/sql-savepoint.html). A claim is fenced: every write of a drain names its
``job_id`` and matches no row once the row was given to another drain.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import ARRAY, BigInteger, LargeBinary, Text, bindparam, text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.exc import IntegrityError

from src.db.rowcount import rows_affected
from src.domain.phone_processing import (
    MAX_CRASHES,
    ORIGINAL_NOT_STORED,
    PROCESSING_FAILED,
    PROCESSING_FAILED_WORDS,
)


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

_KEYS = ARRAY(BigInteger())
_UUIDS = ARRAY(UUID(as_uuid=True))
_TEXTS = ARRAY(Text())
_BYTES = ARRAY(LargeBinary())

UQ_ORIGINAL_ID: Final = 'uq_phone_uploads_original_id'
QUEUED: Final = 'queued'
WAITING: Final = 'waiting'
FAILED: Final = 'failed'

_COLUMNS: Final = (
    'upload_key, device_key, role, content_sha256, imohash, size_bytes, kept_key, extension, image_id, '
    'of_image_id, local_ref, client_name, state, due_at, job_id, crashes, last_error_code, '
    'last_error_message, created_at, updated_at'
)

INSERT_SQL = text(
    f"""INSERT INTO phone_uploads
  (project_id, device_key, role, content_sha256, imohash, size_bytes, kept_key, extension, image_id,
   of_image_id, local_ref, client_name, state)
VALUES (:project, :device, :role, :sha, :imohash, :size, :kept, :extension, :image, :of, :local_ref,
        :client_name, :state)
ON CONFLICT (project_id, content_sha256, role) DO NOTHING
RETURNING {_COLUMNS}"""  # nosec B608
)

BY_CONTENT_SQL = text(
    f"""SELECT {_COLUMNS} FROM phone_uploads
WHERE project_id = :project AND content_sha256 = ANY(CAST(:shas AS bytea[]))"""  # nosec B608
).bindparams(bindparam('shas', type_=_BYTES))

LOCK_ORIGINAL_SQL = text(
    f"""SELECT {_COLUMNS} FROM phone_uploads
WHERE project_id = :project AND role = 'original' AND image_id = :image
FOR SHARE"""  # nosec B608
)

LIVE_ORIGIN_IDS_SQL = text(
    """SELECT image_id FROM phone_uploads
WHERE project_id = :project AND role = 'original' AND image_id = ANY(CAST(:ids AS uuid[]))
  AND state IN ('queued', 'processing')"""
).bindparams(bindparam('ids', type_=_UUIDS))

REQUEUE_FAILED_SQL = text(
    f"""UPDATE phone_uploads
SET state = :state, due_at = now(), job_id = NULL, crashes = 0, last_error_code = NULL,
    last_error_message = NULL, updated_at = now()
WHERE upload_key = :key AND project_id = :project AND state = 'failed'
RETURNING {_COLUMNS}"""  # nosec B608
)

RESET_DEAD_SQL = text(
    """UPDATE phone_uploads
SET state = CASE WHEN crashes + 1 >= :max_crashes THEN 'failed' ELSE 'queued' END,
    crashes = crashes + 1,
    job_id = NULL,
    last_error_code = CASE WHEN crashes + 1 >= :max_crashes THEN :code ELSE last_error_code END,
    last_error_message = CASE WHEN crashes + 1 >= :max_crashes THEN :message ELSE last_error_message END,
    updated_at = now()
WHERE project_id = :project AND state = 'processing'
RETURNING state, role, image_id"""
)

RETRY_GIVEN_UP_SQL = text(
    """UPDATE phone_uploads
SET state = 'queued', due_at = now(), crashes = :crashes, last_error_code = NULL,
    last_error_message = NULL, updated_at = now()
WHERE project_id = :project AND state = 'failed' AND last_error_code = :code AND updated_at < :before
RETURNING image_id"""
)

MEMBERS_WAIT_AGAIN_SQL = text(
    """UPDATE phone_uploads
SET state = 'waiting', last_error_code = NULL, last_error_message = NULL, updated_at = now()
WHERE project_id = :project AND state = 'failed' AND last_error_code = :code
  AND of_image_id = ANY(CAST(:ids AS uuid[]))"""
).bindparams(bindparam('ids', type_=_UUIDS))

CLAIM_SQL = text(
    f"""WITH due AS (
  SELECT upload_key, crashes, due_at FROM phone_uploads
  WHERE project_id = :project AND state = 'queued' AND due_at <= now()
  ORDER BY due_at, upload_key
  LIMIT :n
  FOR UPDATE SKIP LOCKED),
ranked AS (
  SELECT upload_key, row_number() OVER oldest AS place, count(*) FILTER (WHERE crashes > 0) OVER oldest AS crashed
  FROM due WINDOW oldest AS (ORDER BY due_at, upload_key))
UPDATE phone_uploads
SET state = 'processing', job_id = :job, last_error_code = NULL, last_error_message = NULL,
    updated_at = now()
WHERE upload_key IN (SELECT upload_key FROM ranked WHERE crashed = 0 OR place = 1)
RETURNING {_COLUMNS}"""  # nosec B608
)

FINISH_STORED_SQL = text(
    """DELETE FROM phone_uploads
WHERE project_id = :project AND upload_key = ANY(CAST(:keys AS bigint[]))
  AND job_id = :job AND state = 'processing'
RETURNING role, image_id"""
).bindparams(bindparam('keys', type_=_KEYS))

RELEASE_MEMBERS_SQL = text(
    """UPDATE phone_uploads
SET state = 'queued', due_at = now(), updated_at = now()
WHERE project_id = :project AND state = 'waiting' AND of_image_id = ANY(CAST(:ids AS uuid[]))"""
).bindparams(bindparam('ids', type_=_UUIDS))

FAIL_MEMBERS_SQL = text(
    """UPDATE phone_uploads
SET state = 'failed', last_error_code = :code, last_error_message = :message, updated_at = now()
WHERE project_id = :project AND state = 'waiting' AND of_image_id = ANY(CAST(:ids AS uuid[]))"""
).bindparams(bindparam('ids', type_=_UUIDS))

DEFER_SQL = text(
    """UPDATE phone_uploads
SET state = 'queued', due_at = now() + make_interval(secs => :pause), job_id = NULL, last_error_code = :code,
    last_error_message = :message, updated_at = now()
WHERE project_id = :project AND upload_key = ANY(CAST(:keys AS bigint[]))
  AND job_id = :job AND state = 'processing'"""
).bindparams(bindparam('keys', type_=_KEYS))

FAIL_SQL = text(
    """UPDATE phone_uploads u
SET state = 'failed', job_id = NULL, last_error_code = f.code, last_error_message = f.message,
    updated_at = now()
FROM unnest(CAST(:keys AS bigint[]), CAST(:codes AS text[]), CAST(:messages AS text[]))
     AS f(upload_key, code, message)
WHERE u.project_id = :project AND u.upload_key = f.upload_key AND u.job_id = :job
  AND u.state = 'processing'
RETURNING u.role, u.image_id"""
).bindparams(
    bindparam('keys', type_=_KEYS),
    bindparam('codes', type_=_TEXTS),
    bindparam('messages', type_=_TEXTS),
)

HAS_DUE_SQL = text(
    """SELECT EXISTS (
  SELECT 1 FROM phone_uploads WHERE project_id = :project AND state = 'queued' AND due_at <= now())"""
)

HAS_OPEN_SQL = text(
    """SELECT EXISTS (
  SELECT 1 FROM phone_uploads WHERE project_id = :project AND state = 'queued' AND due_at <= now())
  OR EXISTS (SELECT 1 FROM phone_uploads WHERE project_id = :project AND state = 'processing')"""
)

LIVE_COUNT_SQL = text(
    """SELECT count(*) FROM (
  SELECT 1 FROM phone_uploads
  WHERE project_id = :project AND state IN ('queued', 'waiting', 'processing')
  LIMIT :cap) s"""
)

DEVICE_COUNTS_SQL = text(
    """SELECT device_key, (state = 'failed') AS failed, count(DISTINCT COALESCE(of_image_id, image_id)) AS n
FROM phone_uploads
WHERE project_id = :project AND device_key = ANY(CAST(:keys AS bigint[]))
GROUP BY device_key, (state = 'failed')"""
).bindparams(bindparam('keys', type_=_KEYS))

DEVICE_NOTES_SQL = text(
    """SELECT DISTINCT ON (device_key, (state = 'failed')) device_key, (state = 'failed') AS failed,
  last_error_message
FROM phone_uploads
WHERE project_id = :project AND device_key = ANY(CAST(:keys AS bigint[]))
  AND last_error_message IS NOT NULL
ORDER BY device_key, (state = 'failed'), updated_at DESC"""
).bindparams(bindparam('keys', type_=_KEYS))

DELETE_FAILED_OF_DEVICE_SQL = text(
    """DELETE FROM phone_uploads
WHERE project_id = :project AND device_key = :device AND state = 'failed'"""
)

DELETE_FAILED_ORPHANS_SQL = text(
    """DELETE FROM phone_uploads
WHERE project_id = :project AND device_key IS NULL AND state = 'failed' AND updated_at < :before"""
)


class ImageIdTakenError(Exception):
    """A live original already holds the image id the new upload asked for (``uq_phone_uploads_original_id``): the
    caller asks again with the id its SHA-256 gives."""


@dataclass(frozen=True)
class NewUpload:
    """An upload the hook has kept, as the row it becomes."""

    device_key: int | None
    role: str
    content_sha256: bytes
    imohash: str
    size_bytes: int
    kept_key: str
    extension: str
    image_id: uuid.UUID | None
    of_image_id: uuid.UUID | None
    local_ref: str | None
    client_name: str | None
    state: str = QUEUED


@dataclass(frozen=True)
class UploadRow:
    """One ``phone_uploads`` row. ``upload_key`` never leaves the backend."""

    upload_key: int
    device_key: int | None
    role: str
    content_sha256: bytes
    imohash: str
    size_bytes: int
    kept_key: str
    extension: str
    image_id: uuid.UUID | None
    of_image_id: uuid.UUID | None
    local_ref: str | None
    client_name: str | None
    state: str
    due_at: dt.datetime
    job_id: uuid.UUID | None
    crashes: int
    last_error_code: str | None
    last_error_message: str | None
    created_at: dt.datetime
    updated_at: dt.datetime


@dataclass(frozen=True)
class Accepted:
    """The row of an accepted upload and whether this call made it (``False``: the content was already held)."""

    row: UploadRow
    created: bool


@dataclass(frozen=True)
class Reset:
    """What :func:`reset_dead_claims` did: the rows put back in the queue, and the originals that ran out of attempts
    (their ids, so the caller fails the members that wait for them)."""

    requeued: int
    failed_originals: tuple[uuid.UUID, ...]


@dataclass(frozen=True)
class DeviceUploads:
    """What one device has handed over and the server holds: the photos and videos with a file still to finish, those
    with a file that failed (a Live Photo's two files are one photo), and the latest sentence of each (a held-up note, a refusal)."""

    processing: int = 0
    processing_note: str | None = None
    not_stored: int = 0
    not_stored_note: str | None = None


def _row(r: Any) -> UploadRow:
    return UploadRow(**{name: getattr(r, name) for name in UploadRow.__dataclass_fields__})


async def accept(session: AsyncSession, project: uuid.UUID, new: NewUpload) -> Accepted:
    """Insert the upload by its content key; when the content is already held, the first row (``created=False``).

    The insert runs in a savepoint: another live original may hold the answered image id
    (``uq_phone_uploads_original_id``), which raises :class:`ImageIdTakenError` and leaves the transaction usable
    (a violation aborts only the savepoint; https://www.postgresql.org/docs/18/sql-savepoint.html)."""
    params = {
        'project': project,
        'device': new.device_key,
        'role': new.role,
        'sha': new.content_sha256,
        'imohash': new.imohash,
        'size': new.size_bytes,
        'kept': new.kept_key,
        'extension': new.extension,
        'image': new.image_id,
        'of': new.of_image_id,
        'local_ref': new.local_ref,
        'client_name': new.client_name,
        'state': new.state,
    }
    try:
        async with session.begin_nested():
            inserted = (await session.execute(INSERT_SQL, params)).first()
    except IntegrityError as exc:
        if getattr(getattr(exc.orig, 'diag', None), 'constraint_name', None) == UQ_ORIGINAL_ID:
            raise ImageIdTakenError(str(new.image_id)) from exc
        raise
    if inserted is not None:
        return Accepted(_row(inserted), created=True)
    held = (await by_content(session, project, [new.content_sha256])).get(new.content_sha256, [])
    existing = next((r for r in held if r.role == new.role), None)
    if existing is None:
        # the first writer rolled back between our conflict and this read: the content is free again
        msg = 'the row that held this content is gone'
        raise LookupError(msg)
    return Accepted(existing, created=False)


async def by_content(
    session: AsyncSession, project: uuid.UUID, shas: Sequence[bytes]
) -> dict[bytes, list[UploadRow]]:
    """The rows that hold each SHA-256 (one per role), by set."""
    if not shas:
        return {}
    rows = await session.execute(BY_CONTENT_SQL, {'project': project, 'shas': list(shas)})
    held: dict[bytes, list[UploadRow]] = {}
    for r in rows:
        held.setdefault(bytes(r.content_sha256), []).append(_row(r))
    return held


async def lock_original(
    session: AsyncSession, project: uuid.UUID, image_id: uuid.UUID
) -> UploadRow | None:
    """The accepted row of an original, in any state, share-locked until the transaction ends: the close of that
    original takes the row for update, so a member written under this lock is released or refused by it, never lost."""
    found = (
        await session.execute(LOCK_ORIGINAL_SQL, {'project': project, 'image': image_id})
    ).first()
    return None if found is None else _row(found)


async def live_original_ids(
    session: AsyncSession, project: uuid.UUID, ids: Sequence[uuid.UUID]
) -> set[uuid.UUID]:
    """Which of ``ids`` are originals the server holds the bytes of and has not stored yet (``queued`` or
    ``processing``)."""
    if not ids:
        return set()
    rows = await session.execute(LIVE_ORIGIN_IDS_SQL, {'project': project, 'ids': sorted(set(ids))})
    return {r.image_id for r in rows}


async def requeue_failed(
    session: AsyncSession, project: uuid.UUID, upload_key: int, state: str = QUEUED
) -> UploadRow:
    """A ``failed`` row back to ``state`` (``queued``, due now; ``waiting`` for a member whose original is not stored
    yet) with its error and crashes cleared: a phone sent the file again."""
    found = (
        await session.execute(
            REQUEUE_FAILED_SQL, {'project': project, 'key': upload_key, 'state': state}
        )
    ).first()
    if found is None:
        msg = f'upload {upload_key} is not a failed row'
        raise LookupError(msg)
    return _row(found)


async def reset_dead_claims(session: AsyncSession, project: uuid.UUID) -> Reset:
    """Give back every row left ``processing``: each counts one crash and returns to ``queued``; the claim that makes
    :data:`MAX_CRASHES` fails the row ``processing_failed``. Run at the start of a delivery of the drain, when the job
    runtime's fenced claim has made it the library's only one and nothing of its own is in flight: a row that is
    ``processing`` then belongs to an attempt that died."""
    rows = (
        await session.execute(
            RESET_DEAD_SQL,
            {
                'project': project,
                'max_crashes': MAX_CRASHES,
                'code': PROCESSING_FAILED,
                'message': PROCESSING_FAILED_WORDS,
            },
        )
    ).all()
    failed = tuple(r.image_id for r in rows if r.state == FAILED and r.image_id is not None)
    return Reset(requeued=sum(r.state == QUEUED for r in rows), failed_originals=failed)


async def claim_due(
    session: AsyncSession, project: uuid.UUID, job_id: uuid.UUID, limit: int
) -> list[UploadRow]:
    """Claim up to ``limit`` due ``queued`` rows for ``job_id``, oldest first. ``SKIP LOCKED`` passes a row another
    transaction holds (two drains never get the same row); the claim stamps the job, which fences every later write.

    A row that was in a batch that died is claimed alone: which photo of the batch was at fault is not known, so the
    next crash must be charged to one photo and not to its neighbours. The claim is the oldest due row when that one
    was in a crash, else the clean rows before the first that was."""
    rows = await session.execute(CLAIM_SQL, {'project': project, 'job': job_id, 'n': limit})
    return sorted((_row(r) for r in rows), key=lambda u: (u.due_at, u.upload_key))


async def retry_given_up(session: AsyncSession, project: uuid.UUID, before: dt.datetime) -> int:
    """Queue the ``processing_failed`` rows last changed before ``before`` again, with one claim left (so each runs
    alone and one more crash gives it up until the next time), and let their members wait for them; the number
    queued. The server holds the bytes and a phone does not send them again, so nothing else would try."""
    again = (
        await session.execute(
            RETRY_GIVEN_UP_SQL,
            {
                'project': project,
                'before': before,
                'code': PROCESSING_FAILED,
                'crashes': MAX_CRASHES - 1,
            },
        )
    ).all()
    originals = sorted({r.image_id for r in again if r.image_id is not None})
    if originals:
        await session.execute(
            MEMBERS_WAIT_AGAIN_SQL,
            {'project': project, 'ids': originals, 'code': ORIGINAL_NOT_STORED},
        )
    return len(again)


async def finish_stored(
    session: AsyncSession, project: uuid.UUID, job_id: uuid.UUID, keys: Sequence[int]
) -> list[uuid.UUID]:
    """Delete the rows of photos that are stored; the image ids of the originals among them (their waiting members
    are released next). Rows another drain now holds are not touched."""
    if not keys:
        return []
    rows = await session.execute(
        FINISH_STORED_SQL, {'project': project, 'job': job_id, 'keys': sorted(set(keys))}
    )
    return [r.image_id for r in rows if r.role == 'original' and r.image_id is not None]


async def release_members(
    session: AsyncSession, project: uuid.UUID, original_ids: Sequence[uuid.UUID]
) -> int:
    """The ``waiting`` members of these stored originals become ``queued`` and due now."""
    if not original_ids:
        return 0
    result = await session.execute(
        RELEASE_MEMBERS_SQL, {'project': project, 'ids': sorted(set(original_ids))}
    )
    return rows_affected(result)


async def fail_members_of(
    session: AsyncSession,
    project: uuid.UUID,
    original_ids: Sequence[uuid.UUID],
    code: str,
    message: str,
) -> int:
    """The ``waiting`` members of these originals, which could not be stored, fail with ``code``."""
    if not original_ids:
        return 0
    result = await session.execute(
        FAIL_MEMBERS_SQL,
        {'project': project, 'ids': sorted(set(original_ids)), 'code': code, 'message': message},
    )
    return rows_affected(result)


async def defer(
    session: AsyncSession,
    project: uuid.UUID,
    job_id: uuid.UUID,
    keys: Sequence[int],
    pause_s: float,
    code: str | None,
    message: str | None,
) -> int:
    """Put claimed rows back as ``queued``, due ``pause_s`` seconds from now (the database's clock), with the
    transient note (none when the drain only stops); no attempt is spent."""
    if not keys:
        return 0
    result = await session.execute(
        DEFER_SQL,
        {
            'project': project,
            'job': job_id,
            'keys': sorted(set(keys)),
            'pause': pause_s,
            'code': code,
            'message': message,
        },
    )
    return rows_affected(result)


async def fail(
    session: AsyncSession,
    project: uuid.UUID,
    job_id: uuid.UUID,
    rows: Sequence[tuple[int, str, str]],
) -> list[uuid.UUID]:
    """Claimed rows to ``failed``, each as ``(upload_key, code, message)``; the image ids of the originals among
    them, whose waiting members the caller fails next."""
    if not rows:
        return []
    done = await session.execute(
        FAIL_SQL,
        {
            'project': project,
            'job': job_id,
            'keys': [k for k, _, _ in rows],
            'codes': [c for _, c, _ in rows],
            'messages': [m for _, _, m in rows],
        },
    )
    return [r.image_id for r in done if r.role == 'original' and r.image_id is not None]


async def has_due(session: AsyncSession, project: uuid.UUID) -> bool:
    """Whether a ``queued`` row is due now (the drain yields its slice only when work is left)."""
    return bool((await session.execute(HAS_DUE_SQL, {'project': project})).scalar_one())


async def has_open(session: AsyncSession, project: uuid.UUID) -> bool:
    """Whether a ``queued`` row is due or a row is ``processing`` (the tick starts a drain for either)."""
    return bool((await session.execute(HAS_OPEN_SQL, {'project': project})).scalar_one())


async def live_count(session: AsyncSession, project: uuid.UUID, cap: int) -> int:
    """The library's rows still to finish, counted up to ``cap`` (the bound of ``pre-create``)."""
    return int(
        (await session.execute(LIVE_COUNT_SQL, {'project': project, 'cap': cap})).scalar_one()
    )


async def device_summaries(
    session: AsyncSession, project: uuid.UUID, device_keys: Sequence[int]
) -> dict[int, DeviceUploads]:
    """What each of a page of devices has handed over and the server has not finished: two reads for the whole page."""
    if not device_keys:
        return {}
    params: Mapping[str, Any] = {'project': project, 'keys': sorted(set(device_keys))}
    processing: dict[int, int] = {}
    failed: dict[int, int] = {}
    for r in await session.execute(DEVICE_COUNTS_SQL, params):
        (failed if r.failed else processing)[r.device_key] = int(r.n)
    process_note: dict[int, str] = {}
    failed_note: dict[int, str] = {}
    for r in await session.execute(DEVICE_NOTES_SQL, params):
        (failed_note if r.failed else process_note)[r.device_key] = r.last_error_message
    return {
        key: DeviceUploads(
            processing=processing.get(key, 0),
            processing_note=process_note.get(key),
            not_stored=failed.get(key, 0),
            not_stored_note=failed_note.get(key),
        )
        for key in {*processing, *failed}
    }


async def delete_failed_of_device(
    session: AsyncSession, project: uuid.UUID, device_key: int
) -> int:
    """A forgotten phone's ``failed`` rows go with it; its live rows finish (their key becomes ``NULL``)."""
    result = await session.execute(
        DELETE_FAILED_OF_DEVICE_SQL, {'project': project, 'device': device_key}
    )
    return rows_affected(result)


async def delete_failed_orphans(
    session: AsyncSession, project: uuid.UUID, before: dt.datetime
) -> int:
    """``failed`` rows of no device, last changed before ``before``: nothing shows them any more."""
    result = await session.execute(
        DELETE_FAILED_ORPHANS_SQL, {'project': project, 'before': before}
    )
    return rows_affected(result)
