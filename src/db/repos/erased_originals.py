"""The tombstones of originals erased from a read-only source folder (owner ruling M13): the SHA-256 and
size of the content, per project, nothing else.

Every function takes the caller's session and never commits. The reads are by set on the primary key
``(project_id, content_sha256)``: one statement however many hashes. The runner writes a tombstone in
the transaction that deletes the row; ingest and the source scans read them; an explicit re-add clears one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, bindparam, delete, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.db.models.library import ErasedOriginal
from src.db.repos.upserts import any_of


if TYPE_CHECKING:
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
    return int(result.rowcount)  # type: ignore[attr-defined]  # a DML result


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
