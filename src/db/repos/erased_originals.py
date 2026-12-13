"""The tombstones of originals erased from a read-only source folder (owner ruling M13): the SHA-256 and
size of the content, per project, nothing else.

Every function takes the caller's session and never commits. The reads are by set on the primary key
``(project_id, content_sha256)``: one statement however many hashes. The runner writes a tombstone in
the transaction that deletes the row; ingest and the source scans read them; an explicit re-add clears one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import ARRAY, BigInteger, LargeBinary, Text, bindparam, delete, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.db.models.library import ErasedOriginal
from src.db.repos.upserts import any_of
from src.db.rowcount import rows_affected


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Iterable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class Tombstone:
    content_sha256: bytes
    size_bytes: int | None


async def record(
    session: AsyncSession, project_id: uuid.UUID, tombstones: Iterable[Tombstone]
) -> int:
    """Tombstone these contents (one already tombstoned is left as it is); the number written."""
    rows = {t.content_sha256: t for t in tombstones}
    if not rows:
        return 0
    statement = (
        pg_insert(ErasedOriginal)
        .values(
            [
                {
                    'project_id': project_id,
                    'content_sha256': t.content_sha256,
                    'size_bytes': t.size_bytes,
                }
                for t in rows.values()
            ]
        )
        .on_conflict_do_nothing()
        .returning(ErasedOriginal.content_sha256)
    )
    return len((await session.execute(statement)).all())


async def tombstoned(
    session: AsyncSession, project_id: uuid.UUID, shas: Sequence[bytes]
) -> set[bytes]:
    """The hashes among ``shas`` that are tombstoned (the primary key)."""
    wanted = sorted(set(shas))
    if not wanted:
        return set()
    rows = await session.execute(
        select(ErasedOriginal.content_sha256).where(
            ErasedOriginal.project_id == project_id, any_of(ErasedOriginal.content_sha256, wanted)
        )
    )
    return {bytes(r.content_sha256) for r in rows}


async def tombstoned_sizes(session: AsyncSession, project_id: uuid.UUID) -> set[int]:
    """The sizes of the project's tombstoned contents: a scan fingerprints only a new file of one of
    them (the project's rows of the primary key, a few)."""
    rows = await session.execute(
        select(ErasedOriginal.size_bytes)
        .where(ErasedOriginal.project_id == project_id, ErasedOriginal.size_bytes.is_not(None))
        .distinct()
    )
    return {int(r.size_bytes) for r in rows}


async def clear(session: AsyncSession, project_id: uuid.UUID, shas: Sequence[bytes]) -> int:
    """Remove these tombstones: the content was added again on purpose; the number removed."""
    wanted = sorted(set(shas))
    if not wanted:
        return 0
    result = await session.execute(
        delete(ErasedOriginal).where(
            ErasedOriginal.project_id == project_id, any_of(ErasedOriginal.content_sha256, wanted)
        )
    )
    return rows_affected(result)


_PHOTO_SOURCES = text(
    """SELECT content_sha256, size_bytes FROM photos
WHERE project_id = :p AND photo_key = ANY(:keys) AND content_sha256 IS NOT NULL
  AND starts_with(storage_key, :source) AND NOT starts_with(storage_key, :uploads)"""
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))


async def photo_sources(
    session: AsyncSession,
    project_id: uuid.UUID,
    photo_keys: Sequence[int],
    *,
    source_prefix: str,
    upload_prefix: str,
) -> list[Tombstone]:
    """The content of these photos whose original sits in a read-only source folder (their key starts
    with ``source_prefix`` and is not under the project's own uploads), by the photos' primary key; the
    runner tombstones them in the transaction that deletes the rows."""
    rows = await session.execute(
        _PHOTO_SOURCES,
        {
            'p': project_id,
            'keys': sorted(set(photo_keys)),
            'source': source_prefix,
            'uploads': upload_prefix,
        },
    )
    return [Tombstone(bytes(r.content_sha256), int(r.size_bytes)) for r in rows]


# --- quarantine (chapter 9, lane L-QR) -------------------------------------------------------------
#
# A tombstone with ``quarantine_key`` is a file moved into its source's ``.op-quarantine`` folder; one
# with ``source_key`` and no ``quarantine_key`` is a file whose move was refused (it stayed where it
# was). All of them are by the primary key ``(project_id, content_sha256)``, except the list and the
# refusals, which read the partial indexes of revision 0031.

_SHAS = bindparam('shas', type_=ARRAY(LargeBinary()))
_SOURCE_KEYS = bindparam('source_keys', type_=ARRAY(Text()))
_QUARANTINE_KEYS = bindparam('quarantine_keys', type_=ARRAY(Text()))

_MARK_QUARANTINED = text(
    """UPDATE erased_originals e
SET source_key = v.source_key, quarantine_key = v.quarantine_key, quarantined_at = now()
FROM unnest(:shas, :source_keys, :quarantine_keys) AS v(sha, source_key, quarantine_key)
WHERE e.project_id = :p AND e.content_sha256 = v.sha AND e.quarantine_key IS NULL"""
).bindparams(_SHAS, _SOURCE_KEYS, _QUARANTINE_KEYS)
_MARK_REFUSED = text(
    """UPDATE erased_originals e
SET source_key = coalesce(e.source_key, v.source_key)
FROM unnest(:shas, :source_keys) AS v(sha, source_key)
WHERE e.project_id = :p AND e.content_sha256 = v.sha AND e.quarantine_key IS NULL"""
).bindparams(_SHAS, _SOURCE_KEYS)


@dataclass(frozen=True)
class QuarantinedRow:
    content_sha256: bytes
    size_bytes: int | None
    source_key: str
    quarantine_key: str
    quarantined_at: dt.datetime


@dataclass(frozen=True)
class Moved:
    """A tombstone's file moved to ``quarantine_key``, from ``source_key``."""

    content_sha256: bytes
    source_key: str
    quarantine_key: str


async def mark_quarantined(
    session: AsyncSession, project_id: uuid.UUID, moved: Sequence[Moved]
) -> int:
    """Record that these tombstoned files now sit in quarantine; a tombstone already recording one
    is left as it is. The number written."""
    if not moved:
        return 0
    result = await session.execute(
        _MARK_QUARANTINED,
        {
            'p': project_id,
            'shas': [m.content_sha256 for m in moved],
            'source_keys': [m.source_key for m in moved],
            'quarantine_keys': [m.quarantine_key for m in moved],
        },
    )
    return rows_affected(result)


async def mark_refused(
    session: AsyncSession, project_id: uuid.UUID, refused: Sequence[tuple[bytes, str]]
) -> int:
    """Record, as ``(content, source key)``, the files whose move was refused: they stay in place and
    their tombstone names where. The number written."""
    if not refused:
        return 0
    result = await session.execute(
        _MARK_REFUSED,
        {
            'p': project_id,
            'shas': [sha for sha, _ in refused],
            'source_keys': [key for _, key in refused],
        },
    )
    return rows_affected(result)


# Q1: newest first over ix_erased_originals_quarantine (the partial index); the sha breaks ties.
_QUARANTINE_FIRST = text(
    """SELECT content_sha256, size_bytes, source_key, quarantine_key, quarantined_at FROM erased_originals
WHERE project_id = :p AND quarantine_key IS NOT NULL
ORDER BY quarantined_at DESC, content_sha256 DESC LIMIT :n"""
)
# row-comparison keyset kept: baselined in rls_leakproof.txt with its plan test; the range form (queries.keyset.range_after) changes the plan and needs a plan test against PostgreSQL first
_QUARANTINE_AFTER = text(
    """SELECT content_sha256, size_bytes, source_key, quarantine_key, quarantined_at FROM erased_originals
WHERE project_id = :p AND quarantine_key IS NOT NULL AND quarantined_at <= :at
  AND (quarantined_at, content_sha256) < (:at, :sha)
ORDER BY quarantined_at DESC, content_sha256 DESC LIMIT :n"""
)
_QUARANTINE_COUNT = text(
    """SELECT count(*) FROM (SELECT 1 FROM erased_originals
WHERE project_id = :p AND quarantine_key IS NOT NULL LIMIT :cap) AS capped"""
)
_QUARANTINE_BY_SHA = text(
    """SELECT content_sha256, size_bytes, source_key, quarantine_key, quarantined_at FROM erased_originals
WHERE project_id = :p AND content_sha256 = ANY(:shas) AND quarantine_key IS NOT NULL"""
).bindparams(_SHAS)
_REFUSED = text(
    """SELECT source_key FROM erased_originals
WHERE project_id = :p AND source_key IS NOT NULL AND quarantine_key IS NULL
ORDER BY erased_at DESC LIMIT :n"""
)


def _quarantined(r: Any) -> QuarantinedRow:
    return QuarantinedRow(
        bytes(r.content_sha256),
        None if r.size_bytes is None else int(r.size_bytes),
        r.source_key,
        r.quarantine_key,
        r.quarantined_at,
    )


async def quarantine_page(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    after: tuple[dt.datetime, bytes] | None,
    limit: int,
) -> list[QuarantinedRow]:
    """Q1: the quarantined files, newest first, ``limit`` of them after the keyset ``after``."""
    if after is None:
        rows = await session.execute(_QUARANTINE_FIRST, {'p': project_id, 'n': limit})
    else:
        rows = await session.execute(
            _QUARANTINE_AFTER, {'p': project_id, 'at': after[0], 'sha': after[1], 'n': limit}
        )
    return [_quarantined(r) for r in rows]


async def quarantine_count(session: AsyncSession, project_id: uuid.UUID, cap: int) -> int:
    """The quarantined files, counted up to ``cap`` (a larger list reads as ``cap``)."""
    return int(
        (await session.execute(_QUARANTINE_COUNT, {'p': project_id, 'cap': cap})).scalar_one()
    )


async def quarantined_by_sha(
    session: AsyncSession, project_id: uuid.UUID, shas: Sequence[bytes]
) -> list[QuarantinedRow]:
    """The quarantined files with these contents (the primary key)."""
    if not shas:
        return []
    rows = await session.execute(_QUARANTINE_BY_SHA, {'p': project_id, 'shas': sorted(set(shas))})
    return [_quarantined(r) for r in rows]


async def refused_moves(session: AsyncSession, project_id: uuid.UUID, limit: int) -> list[str]:
    """The source keys of the files whose move quarantine refused, latest first."""
    rows = await session.execute(_REFUSED, {'p': project_id, 'n': limit})
    return [r.source_key for r in rows]


_QUARANTINABLE_TRASHED = text(
    """SELECT count(*) FROM photo_state s JOIN photos p
  ON p.project_id = s.project_id AND p.photo_key = s.photo_key
WHERE s.project_id = :p AND s.trashed_at IS NOT NULL AND s.trashed_at <= :watermark
  AND p.content_sha256 IS NOT NULL AND starts_with(p.storage_key, 'source/')
  AND NOT starts_with(p.storage_key, :project_state)"""
)


async def quarantinable_trashed(
    session: AsyncSession, project_id: uuid.UUID, watermark: dt.datetime, project_state_prefix: str
) -> int:
    """T1: the trashed photos up to ``watermark`` whose original sits in a source folder (not the
    project's own ``project_state`` root): the files emptying the trash would move with quarantine on
    (the trash index, then the photos' primary key)."""
    return int(
        (
            await session.execute(
                _QUARANTINABLE_TRASHED,
                {'p': project_id, 'watermark': watermark, 'project_state': project_state_prefix},
            )
        ).scalar_one()
    )
