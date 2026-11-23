"""The tombstones of originals erased from a read-only source folder (owner ruling M13): the SHA-256 and
size of the content, per project, nothing else.

Every function takes the caller's session and never commits. The reads are by set on the primary key
``(project_id, content_sha256)``: one statement however many hashes. The runner writes a tombstone in
the transaction that deletes the row; ingest and the source scans read them; an explicit re-add clears one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import delete, select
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
    size_bytes: int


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
        select(ErasedOriginal.size_bytes).where(ErasedOriginal.project_id == project_id).distinct()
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
