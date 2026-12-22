"""Photos: insert, load, the photo lock and the imohash advisory locks (15a sections 2.1 and 7).

Every function takes a session already inside ``project_tx`` and never commits. The wire id of a
photo is its content-derived ``image_id`` (32 hex digits); the repository converts to and from the
``uuid`` column through :mod:`src.domain.wire_ids`.

The duplicate check of ingest is the unique key itself: ``insert_photos`` answers the photos it
stored, and a photo that already existed is absent from the answer (``ON CONFLICT DO NOTHING``).
The sorted advisory locks on the imohash (#358) live here, rank 3 of the lock order. The locks on a stored
original's SHA-256 (class ``LIBRARY_ORIGINAL_HASH``) follow them, before any row lock.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import (
    ColumnElement,
    DateTime,
    Select,
    column,
    exists,
    func,
    literal,
    literal_column,
    null,
    select,
    table,
    text,
    update,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.config.advisory_locks import LIBRARY_ORIGINAL_HASH
from src.db.models.gallery import PhotoState
from src.db.models.photos import Photo, PhotoCapture
from src.db.params import chunked_rows
from src.db.repos.state import store_states
from src.db.repos.upserts import any_of
from src.db.rowcount import rows_affected
from src.domain.storage_keys import make_key
from src.domain.wire_ids import to_uuid, to_wire


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

__all__ = [
    'NewPhoto',
    'PhotoIdentity',
    'PhotoRow',
    'Repoint',
    'ingest_summary',
    'ingest_summary_days_statement',
    'ingest_summary_sources_statement',
    'insert_photos',
    'keys_still_held',
    'known_source_identifiers',
    'known_source_identifiers_statement',
    'known_storage_keys',
    'known_storage_keys_statement',
    'load_photos',
    'located_captures',
    'lock_imohashes',
    'lock_original_hashes',
    'lock_storage_keys',
    'photo_added_since',
    'photo_added_since_statement',
    'photo_keys_by_image_id',
    'photo_names',
    'photo_page',
    'photos_by_sha256',
    'photos_by_sha256_statement',
    'repoint_photos',
    'set_source_state',
    'set_source_versions',
]


@dataclass(frozen=True)
class PhotoIdentity:
    """What names a photo's content: enough to find out whether the project already holds it."""

    image_id: str
    imohash: bytes
    content_sha256: bytes


@dataclass(frozen=True)
class NewPhoto(PhotoIdentity):
    storage_key: str
    size_bytes: int
    width: int
    height: int
    frame: int
    decode_route: str
    source: str
    source_identifier: str | None = None
    ingest_run_tag: str | None = None
    ingest_job_id: uuid.UUID | None = None
    ingest_request_id: str | None = None
    source_state: str = 'present'
    client_metadata: Any | None = None
    media_kind: str = 'photo'
    """``video`` for a video registered as a library item (``register_videos``); written once, here."""
    source_version: str | None = None
    """``<mtime_ns>:<size>`` of the folder file the content was read from; ``None``: no folder file (an upload, a
    store original, an object) or not known."""


@dataclass(frozen=True)
class PhotoRow:
    photo_key: int
    image_id: str
    imohash: bytes
    content_sha256: bytes | None
    storage_key: str
    size_bytes: int
    width: int
    height: int
    frame: int
    source_state: str
    decode_route: str
    source: str


def _values(project_id: uuid.UUID, photo: NewPhoto) -> dict[str, object]:
    return {
        'project_id': project_id,
        'image_id': to_uuid(photo.image_id),
        'imohash': photo.imohash,
        'content_sha256': photo.content_sha256,
        'storage_key': photo.storage_key,
        'size_bytes': photo.size_bytes,
        'width': photo.width,
        'height': photo.height,
        'frame': photo.frame,
        'decode_route': photo.decode_route,
        'source': photo.source,
        'source_identifier': photo.source_identifier,
        'ingest_run_tag': photo.ingest_run_tag,
        'ingest_job_id': photo.ingest_job_id,
        'ingest_request_id': photo.ingest_request_id,
        'source_state': photo.source_state,
        'media_kind': photo.media_kind,
        'source_version': photo.source_version,
        # SQL NULL, not the JSON value null a bare None would store in a JSONB column
        'client_metadata': null() if photo.client_metadata is None else photo.client_metadata,
    }


async def insert_photos(
    session: AsyncSession, project_id: uuid.UUID, photos: Sequence[NewPhoto]
) -> dict[str, int]:
    """Insert the photos; the wire id to ``photo_key`` of those stored now. A photo that already
    exists (a retry, or the same bytes again) is not in the answer and is left as it was. Each stored
    photo counts in ``sum_photos`` and gets its zero ``photo_counts`` row (``store_states``)."""
    stored: dict[str, int] = {}
    rows = [_values(project_id, p) for p in photos]
    for chunk in chunked_rows(rows):
        result = await session.execute(
            pg_insert(Photo)
            .values(chunk)
            .on_conflict_do_nothing(index_elements=['project_id', 'image_id'])
            .returning(Photo.photo_key, Photo.image_id)
        )
        stored.update({to_wire(r.image_id): r.photo_key for r in result})
    await store_states(session, project_id, photos_added=sorted(stored.values()))
    return stored


def photo_keys_by_image_id_statement(
    project_id: uuid.UUID, wanted: Sequence[uuid.UUID], *, with_locked: bool = False
) -> Select[*tuple[Any, ...]]:
    """The statement of :func:`photo_keys_by_image_id`, for ``wanted`` ids; its plan is tested as the
    application role."""
    statement = (
        select(Photo.image_id, Photo.photo_key)
        .where(Photo.project_id == project_id, any_of(Photo.image_id, wanted))
        .order_by(Photo.photo_key)
    )
    if not with_locked:
        statement = statement.where(
            ~exists().where(PhotoState.photo_key == Photo.photo_key, PhotoState.locked)
        )
    return statement


async def photo_keys_by_image_id(
    session: AsyncSession,
    project_id: uuid.UUID,
    image_ids: Iterable[str],
    *,
    with_locked: bool = False,
) -> dict[str, int]:
    """The photos of the project among ``image_ids``, by wire id (one query, key order).

    A photo in the locked folder is not among them unless ``with_locked``: its id names nothing to every
    surface that does not belong to the folder (chapter 13, INTERFACE section 10), so a copied id opens nothing
    (``photo_state``'s primary key, one probe per photo)."""
    wanted = sorted({to_uuid(i) for i in image_ids})
    if not wanted:
        return {}
    rows = await session.execute(
        photo_keys_by_image_id_statement(project_id, wanted, with_locked=with_locked)
    )
    return {to_wire(r.image_id): r.photo_key for r in rows}


def photos_by_sha256_statement(
    project_id: uuid.UUID, sha256s: Sequence[bytes]
) -> Select[*tuple[Any, ...]]:
    """The photos of the project among these SHA-256 values (``uq_photos_sha256``; ``= ANY``
    implies the partial index's ``IS NOT NULL``)."""
    return select(Photo.content_sha256, Photo.photo_key, Photo.image_id).where(
        Photo.project_id == project_id, any_of(Photo.content_sha256, sha256s)
    )


async def photos_by_sha256(
    session: AsyncSession, project_id: uuid.UUID, sha256s: Iterable[bytes]
) -> dict[bytes, tuple[int, str]]:
    """The photos of the project that hold these exact bytes: SHA-256 to ``(photo_key, image_id)``
    (one query on ``uq_photos_sha256``)."""
    wanted = sorted(set(sha256s))
    if not wanted:
        return {}
    rows = await session.execute(photos_by_sha256_statement(project_id, wanted))
    return {
        bytes(r.content_sha256): (r.photo_key, to_wire(r.image_id))
        for r in rows
        if r.content_sha256 is not None
    }


async def load_photos(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Iterable[int]
) -> list[PhotoRow]:
    wanted = sorted(set(photo_keys))
    if not wanted:
        return []
    rows = await session.execute(
        select(Photo)
        .where(Photo.project_id == project_id, any_of(Photo.photo_key, wanted))
        .order_by(Photo.photo_key)
    )
    return [
        PhotoRow(
            p.photo_key, to_wire(p.image_id), p.imohash, p.content_sha256, p.storage_key,
            p.size_bytes, p.width, p.height, p.frame, p.source_state, p.decode_route, p.source,
        )
        for p in rows.scalars()
    ]  # fmt: skip


async def photo_names(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Iterable[int]
) -> dict[int, tuple[str | None, str]]:
    """``{photo_key: (client identifier or None, storage key)}`` of the photos that exist: the two
    names a photo goes by (one read by primary key)."""
    wanted = sorted(set(photo_keys))
    if not wanted:
        return {}
    rows = await session.execute(
        select(Photo.photo_key, Photo.source_identifier, Photo.storage_key).where(
            Photo.project_id == project_id, any_of(Photo.photo_key, wanted)
        )
    )
    return {key: (identifier, storage) for key, identifier, storage in rows.all()}


_LOCK_KEYS = text(
    'SELECT pg_advisory_xact_lock(hashtextextended(q.k, 0)) FROM '
    '(SELECT k FROM unnest(CAST(:keys AS text[])) WITH ORDINALITY AS t(k, n) '
    'ORDER BY n OFFSET 0) AS q'
)


async def _lock_in_order(session: AsyncSession, keys: Sequence[str]) -> None:
    """``pg_advisory_xact_lock`` on a 64-bit hash of every key, held to the end of the transaction, taken one after
    the other in the order given (callers pass them sorted, so two transactions that take several locks never wait on
    each other in a cycle: https://www.postgresql.org/docs/18/explicit-locking.html, "Deadlocks"). Two keys that share
    a hash only wait for each other.

    One statement: the ordered subquery with ``OFFSET 0`` is the documented shape for a locking function over a
    derived row set (same page, "Advisory Locks")."""
    if keys:
        await session.execute(_LOCK_KEYS, {'keys': list(keys)})


def _lock_key(project_id: uuid.UUID, imohash: str) -> str:
    return f'imohash:{project_id}:{imohash}'


def _storage_lock_key(project_id: uuid.UUID, storage_key: str) -> str:
    return f'storagekey:{project_id}:{storage_key}'


async def lock_imohashes(
    session: AsyncSession, project_id: uuid.UUID, imohashes: Sequence[str]
) -> None:
    """Lock the (project, imohash) of every ``imohash`` to the end of the transaction, in the order given (callers
    pass them sorted; see :func:`_lock_in_order`)."""
    await _lock_in_order(session, [_lock_key(project_id, h) for h in imohashes])


async def lock_storage_keys(
    session: AsyncSession, project_id: uuid.UUID, storage_keys: Sequence[str]
) -> None:
    """Lock the (project, storage key) of every folder key an ingest writes, to the end of the transaction, in the
    order given (callers pass them sorted, after the imohash locks and before the original-hash locks, so the lock
    order is the same in every transaction). It is what makes "one present photo per folder key" true without a
    unique index (plan section 8): two ingests of one key take turns, and the second re-reads the key under the
    lock. The key text can never equal an imohash lock's, so the two kinds only share the hash space."""
    await _lock_in_order(session, [_storage_lock_key(project_id, k) for k in storage_keys])


# The two-key form takes an int4 second key, which hashtext gives (hashtextextended is int8); the
# one-key and two-key forms never collide (https://www.postgresql.org/docs/18/explicit-locking.html,
# "Advisory Locks").
_LOCK_ORIGINALS = text(
    f'SELECT pg_advisory_xact_lock({LIBRARY_ORIGINAL_HASH}, '  # nosec B608  an int constant
    "hashtext(CAST(:project_key AS text) || ':' || q.k)) "
    'FROM (SELECT k FROM unnest(CAST(:keys AS text[])) AS t(k) ORDER BY k OFFSET 0) AS q'
)


async def lock_original_hashes(
    session: AsyncSession, project_lock_key: int, sha256_hexes: Sequence[str]
) -> None:
    """Lock each stored original's SHA-256 (hex) in the project to the end of the transaction, in
    sorted order, one statement.

    Every writer that records a row naming a stored original takes it after the imohash locks and
    before its row locks; the erasure of an original takes it alone, then re-checks that no row
    names the original, so neither can wait on the other in a cycle (15a section 7)."""
    keys = sorted(set(sha256_hexes))
    if not keys:
        return
    await session.execute(_LOCK_ORIGINALS, {'project_key': project_lock_key, 'keys': keys})


SET_SOURCE_VERSIONS_SQL = text(
    'UPDATE photos p SET source_version = v.version '
    'FROM unnest(CAST(:keys AS bigint[]), CAST(:versions AS text[])) AS v(photo_key, version) '
    'WHERE p.project_id = :project AND p.photo_key = v.photo_key '
    'AND p.source_version IS DISTINCT FROM v.version'
)
SET_UNSET_SOURCE_VERSIONS_SQL = text(str(SET_SOURCE_VERSIONS_SQL) + ' AND p.source_version IS NULL')
SET_VERSIONS_OF_CONTENT_SQL = text(
    'UPDATE photos p SET source_version = v.version '
    'FROM unnest(CAST(:keys AS bigint[]), CAST(:versions AS text[]), CAST(:shas AS bytea[])) '
    'AS v(photo_key, version, sha) '
    'WHERE p.project_id = :project AND p.photo_key = v.photo_key '
    'AND p.source_version IS DISTINCT FROM v.version AND p.content_sha256 = v.sha'
)


async def set_source_versions(
    session: AsyncSession,
    project_id: uuid.UUID,
    rows: Sequence[tuple[int, str]],
    *,
    only_unset: bool = False,
    of_content: Mapping[int, bytes] | None = None,
) -> int:
    """Record the version of the file each photo's content came from, ``(photo_key, version)``: one statement for
    all of them over the primary key (the documented ``unnest`` set form,
    https://www.postgresql.org/docs/18/functions-array.html). A photo that already holds the version is not written.
    The last version given for a photo wins. With ``only_unset`` (the backfill) a photo that has a version keeps it,
    so a re-run writes nothing and a later ingest's version is never overwritten. With ``of_content`` (a touch: the
    file holds the bytes the photo holds) a photo is written only while its ``content_sha256`` is still the one given,
    so a refresh that committed meanwhile is not stamped with the old file's version. The arrays are in ``photo_key``
    order, so concurrent writers take row locks in one order. The number of photos written."""
    ordered = sorted(dict(rows).items())
    if not ordered:
        return 0
    params: dict[str, Any] = {
        'project': project_id,
        'keys': [k for k, _ in ordered],
        'versions': [v for _, v in ordered],
    }
    if of_content is not None:
        params['shas'] = [of_content[k] for k, _ in ordered]
        statement = SET_VERSIONS_OF_CONTENT_SQL
    else:
        statement = SET_UNSET_SOURCE_VERSIONS_SQL if only_unset else SET_SOURCE_VERSIONS_SQL
    result = await session.execute(statement, params)
    return rows_affected(result)


def photo_page_statement(project_id: uuid.UUID, after_photo_key: int, limit: int) -> Select[Any]:
    """The next ``limit`` photo keys of a project after ``after_photo_key``, in key order
    (``ix_photos_project_photo``)."""
    return (
        select(Photo.photo_key)
        .where(Photo.project_id == project_id, Photo.photo_key > after_photo_key)
        .order_by(Photo.photo_key)
        .limit(limit)
    )


async def photo_page(
    session: AsyncSession, project_id: uuid.UUID, *, after_photo_key: int, limit: int
) -> list[int]:
    """A keyset page of the project's photo keys (a walk over every photo, one page a statement)."""
    rows = await session.execute(photo_page_statement(project_id, after_photo_key, limit))
    return [r.photo_key for r in rows]


def located_captures_statement(photo_keys: Sequence[int]) -> Select[Any]:
    """The capture rows of ``photo_keys`` that hold a position, locked for the rewrite
    (the ``photo_capture`` primary key)."""
    return (
        select(PhotoCapture)
        .where(any_of(PhotoCapture.photo_key, photo_keys), PhotoCapture.lat.is_not(None))
        .order_by(PhotoCapture.photo_key)
        .with_for_update()
    )


def captures_statement(photo_keys: Sequence[int]) -> Select[Any]:
    """The capture rows of ``photo_keys``, locked for the rewrite (the ``photo_capture`` primary
    key)."""
    return (
        select(PhotoCapture)
        .where(any_of(PhotoCapture.photo_key, photo_keys))
        .order_by(PhotoCapture.photo_key)
        .with_for_update()
    )


def _written_columns(rows: Iterable[PhotoCapture]) -> list[dict[str, Any]]:
    """``store_states(capture=...)`` rows: every column a writer may set (not ``project_id``, not a
    generated column, which PostgreSQL lets no statement write)."""
    columns = [
        c.key
        for c in PhotoCapture.__table__.columns
        if c.key != 'project_id' and c.computed is None
    ]
    return [{c: getattr(row, c) for c in columns} for row in rows]


async def captures_for_update(
    session: AsyncSession, photo_keys: Iterable[int]
) -> list[dict[str, Any]]:
    """The capture rows of ``photo_keys``, locked until the caller's transaction ends."""
    keys = sorted(set(photo_keys))
    if not keys:
        return []
    found = await session.execute(captures_statement(keys))
    return _written_columns(found.scalars())


async def located_captures(
    session: AsyncSession, photo_keys: Iterable[int]
) -> list[dict[str, Any]]:
    """The located capture rows of ``photo_keys``, locked until the caller's transaction ends."""
    keys = sorted(set(photo_keys))
    if not keys:
        return []
    found = await session.execute(located_captures_statement(keys))
    return _written_columns(found.scalars())


SUMMARY_DAYS = 14
# Identifiers per read: one array parameter (``= ANY``), so the parameter limit of ``src.db.params``
# does not apply; the size bounds the work of one statement.
IDENTIFIER_CHUNK = 10_000

_DAY: ColumnElement[str] = literal_column("'day'")
_UTC: ColumnElement[str] = literal_column("'UTC'")
_SUM_PHOTOS_NOW = table('sum_photos_now', column('project_id'), column('source'), column('n'))


def ingest_summary_sources_statement(
    project_id: uuid.UUID, run_tag: str | None
) -> Select[*tuple[Any, ...]]:
    """Photo counts by source: the summary view for the whole project (``pk_sum_photos``); for one
    ingest run, the run's photos (``ix_photos_run_tag``)."""
    if run_tag is None:
        return (
            select(_SUM_PHOTOS_NOW.c.source, func.sum(_SUM_PHOTOS_NOW.c.n).label('n'))
            .where(_SUM_PHOTOS_NOW.c.project_id == project_id)
            .group_by(_SUM_PHOTOS_NOW.c.source)
            .order_by(literal_column('n').desc(), _SUM_PHOTOS_NOW.c.source)
        )
    return (
        select(Photo.source, func.count().label('n'))
        .where(Photo.project_id == project_id, Photo.ingest_run_tag == run_tag)
        .group_by(Photo.source)
        .order_by(literal_column('n').desc(), Photo.source)
    )


def ingest_summary_days_statement(
    project_id: uuid.UUID, run_tag: str | None
) -> Select[*tuple[Any, ...]]:
    """Photos added per UTC day over the last ``SUMMARY_DAYS`` days, newest first
    (``ix_photos_created_brin``; ``ix_photos_run_tag`` for one run)."""
    day = func.date_trunc(_DAY, Photo.created_at, _UTC, type_=DateTime(timezone=True))
    since = func.date_trunc(_DAY, func.now(), _UTC, type_=DateTime(timezone=True)) - text(
        f"interval '{SUMMARY_DAYS} days'"
    )
    statement = select(day.label('day'), func.count().label('n')).where(
        Photo.project_id == project_id, Photo.created_at >= since
    )
    if run_tag is not None:
        statement = statement.where(Photo.ingest_run_tag == run_tag)
    return statement.group_by(day).order_by(day.desc())


async def ingest_summary(
    session: AsyncSession, project_id: uuid.UUID, run_tag: str | None
) -> dict[str, Any]:
    """The project's (or one run's) photo counts by source and by day, for ``GET /ingest/status``."""
    sources = (await session.execute(ingest_summary_sources_statement(project_id, run_tag))).all()
    days = (await session.execute(ingest_summary_days_statement(project_id, run_tag))).all()
    return {
        'total': sum(int(r.n) for r in sources),
        'by_source': [{'key': r.source, 'doc_count': int(r.n)} for r in sources],
        'by_day': [
            {
                'key_as_string': r.day.isoformat(),
                'key': int(r.day.timestamp() * 1000),
                'doc_count': int(r.n),
            }
            for r in days
        ],
    }


def photo_added_since_statement(project_id: uuid.UUID, seconds: int) -> Select[*tuple[Any, ...]]:
    """Whether any photo of the project was stored within the last ``seconds`` (one ``EXISTS``;
    ``ix_photos_created_brin`` narrows it to the blocks of that window, then ``project_id`` filters).
    Both sides of the comparison are the database clock."""
    since = func.now() - literal(float(seconds)) * literal_column("interval '1 second'")
    return select(exists().where(Photo.project_id == project_id, Photo.created_at >= since))


async def photo_added_since(session: AsyncSession, project_id: uuid.UUID, seconds: int) -> bool:
    """Whether the project stored a photo within the last ``seconds`` (the ingest-settle test)."""
    return bool((await session.execute(photo_added_since_statement(project_id, seconds))).scalar())


def known_source_identifiers_statement(
    project_id: uuid.UUID, identifiers: Sequence[str]
) -> Select[*tuple[Any, ...]]:
    """The photos whose client identifier is among ``identifiers`` (``ix_photos_source_identifier``;
    ``= ANY`` implies the index's ``IS NOT NULL``)."""
    return (
        select(Photo.source_identifier, Photo.image_id)
        .where(Photo.project_id == project_id, any_of(Photo.source_identifier, list(identifiers)))
        .order_by(Photo.photo_key)
    )


async def known_source_identifiers(
    session: AsyncSession, project_id: uuid.UUID, identifiers: Iterable[str]
) -> dict[str, str]:
    """``{source_identifier: image_id}`` of the identifiers the project already stores (one query a
    chunk of ``IDENTIFIER_CHUNK``; the earliest photo answers an identifier two photos share)."""
    wanted = sorted(set(identifiers))
    found: dict[str, str] = {}
    for start in range(0, len(wanted), IDENTIFIER_CHUNK):
        chunk = wanted[start : start + IDENTIFIER_CHUNK]
        rows = await session.execute(known_source_identifiers_statement(project_id, chunk))
        for row in rows:
            found.setdefault(row.source_identifier, to_wire(row.image_id))
    return found


def known_storage_keys_statement(
    project_id: uuid.UUID, keys: Sequence[str]
) -> Select[*tuple[Any, ...]]:
    """The photos stored under one of ``keys`` (``ix_photos_storage_key``: the project and key, ``photo_key``
    ordered within a key)."""
    return (
        select(Photo.storage_key, Photo.image_id)
        .where(Photo.project_id == project_id, any_of(Photo.storage_key, list(keys)))
        .order_by(Photo.storage_key, Photo.photo_key)
    )


async def known_storage_keys(
    session: AsyncSession, project_id: uuid.UUID, keys: Iterable[str]
) -> dict[str, str]:
    """``{storage_key: image_id}`` of the keys the project already stores a photo under (one query a chunk of
    ``IDENTIFIER_CHUNK``; the earliest photo answers a key two photos share). A photo read in place from a
    source folder is named by its key and carries no client identifier."""
    wanted = sorted(set(keys))
    found: dict[str, str] = {}
    for start in range(0, len(wanted), IDENTIFIER_CHUNK):
        chunk = wanted[start : start + IDENTIFIER_CHUNK]
        for row in await session.execute(known_storage_keys_statement(project_id, chunk)):
            found.setdefault(row.storage_key, to_wire(row.image_id))
    return found


@dataclass(frozen=True)
class Repoint:
    """One photo that follows its file: the key it held, the key it moves to, and the same two files
    as the absolute paths a ``source_identifier`` may name."""

    photo_key: int
    old_key: str
    new_key: str
    old_path: str
    new_path: str


# One statement however many photos move (``unnest`` of five arrays, the documented set form:
# https://www.postgresql.org/docs/18/functions-array.html). The photo matches only while it still holds
# its old key, so a caller that locked the photos and re-read them cannot overwrite a newer key; the
# primary key finds each row (ix_photos_storage_key is not needed).
_REPOINT = text(
    """UPDATE photos p SET
  storage_key = m.new_key,
  source_identifier = CASE WHEN p.source_identifier = m.old_path THEN m.new_path
                           WHEN p.source_identifier = m.old_key THEN m.new_key
                           ELSE p.source_identifier END,
  source_state = 'present'
FROM unnest(CAST(:photo_keys AS bigint[]), CAST(:old_keys AS text[]), CAST(:new_keys AS text[]),
            CAST(:old_paths AS text[]), CAST(:new_paths AS text[]))
  AS m(photo_key, old_key, new_key, old_path, new_path)
WHERE p.project_id = :project AND p.photo_key = m.photo_key AND p.storage_key = m.old_key
RETURNING p.photo_key"""
)


async def repoint_photos(
    session: AsyncSession, project_id: uuid.UUID, moves: Sequence[Repoint]
) -> set[int]:
    """Point each photo at the file it moved to: ``storage_key`` and ``source_state`` ``present``,
    and ``source_identifier`` too when it names the old file (by its path or its key), so the folder
    walk does not take the new path for an unseen file. An identifier that names something else (a
    client id, an object reference) is left. One statement for the whole list; the photo keys that
    were repointed (the others no longer held their old key).

    Raises:
        ValueError: a ``new_key`` is not a key :func:`~src.domain.storage_keys.make_key` builds.
    """
    if not moves:
        return set()
    new_keys = [make_key(*m.new_key.split('/')) for m in moves]
    result = await session.execute(
        _REPOINT,
        {
            'project': project_id,
            'photo_keys': [m.photo_key for m in moves],
            'old_keys': [m.old_key for m in moves],
            'new_keys': new_keys,
            'old_paths': [m.old_path for m in moves],
            'new_paths': [m.new_path for m in moves],
        },
    )
    return {row.photo_key for row in result}


async def keys_still_held(
    session: AsyncSession, project_id: uuid.UUID, storage_keys: Sequence[str]
) -> set[str]:
    """The storage keys among ``storage_keys`` some photo of the project still holds (a file with
    several frames is held by several photos; one statement on ``ix_photos_storage_key``)."""
    if not storage_keys:
        return set()
    rows = await session.execute(
        select(Photo.storage_key)
        .where(Photo.project_id == project_id, any_of(Photo.storage_key, sorted(set(storage_keys))))
        .distinct()
    )
    return set(rows.scalars())


async def set_source_state(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int], state: str
) -> int:
    """Set ``source_state`` on the photos among ``photo_keys`` that hold another state (the primary
    key; a row already in ``state`` is not written). The number of rows changed."""
    wanted = sorted(set(photo_keys))
    if not wanted:
        return 0
    result = await session.execute(
        update(Photo)
        .where(
            Photo.project_id == project_id,
            any_of(Photo.photo_key, wanted),
            Photo.source_state != state,
        )
        .values(source_state=state)
    )
    return rows_affected(result)
