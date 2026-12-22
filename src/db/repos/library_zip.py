"""The reads behind the zip export: how many photos and bytes a chunk of a selection holds, the
capture order of the photos of a zip, and the file facts of one slice of it.

Every function takes a session inside ``project_tx`` and never commits. All three are set reads on
the photo key (``= ANY(:keys)``) that also state the project: under row-level security the policy's own filter is an
``OR`` the planner cannot turn into an index condition, so ``p.project_id = :project`` is what lets the probe use
``ix_photos_project_photo`` (``project_id``, ``photo_key``) on both columns. Never a query per photo.
A trashed photo is left out of all three, as the sidecar export leaves it out.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, bindparam, select, text

from src.db.models.jobs import Job


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable
    from typing import Any

    from sqlalchemy import Select
    from sqlalchemy.ext.asyncio import AsyncSession

# ix_photos_project_photo on (project, photo key), photo_state_pkey on the photo keys.
_TOTALS = text(
    """SELECT count(*) AS n, coalesce(sum(p.size_bytes), 0)::bigint AS size_bytes
FROM photos p JOIN photo_state ps ON ps.photo_key = p.photo_key
WHERE p.project_id = :project AND p.photo_key = ANY(:keys) AND ps.trashed_at IS NULL"""
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))
_ORDER = text(
    """SELECT p.photo_key, p.size_bytes
FROM photos p JOIN photo_state ps ON ps.photo_key = p.photo_key
WHERE p.project_id = :project AND p.photo_key = ANY(:keys) AND ps.trashed_at IS NULL
ORDER BY ps.taken_utc NULLS LAST, p.photo_key"""
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))
_FILES = text(
    """SELECT p.photo_key, p.image_id, p.storage_key, p.source_identifier, p.size_bytes, p.media_kind
FROM photos p
WHERE p.project_id = :project AND p.photo_key = ANY(:keys)"""
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))


@dataclass(frozen=True)
class Totals:
    """The photos a set of keys holds that a zip can take, and their bytes."""

    n: int
    size_bytes: int


@dataclass(frozen=True)
class OrderedPhoto:
    photo_key: int
    size_bytes: int


@dataclass(frozen=True)
class PhotoFile:
    """What the zip needs to find and name one photo's original."""

    photo_key: int
    image_id: uuid.UUID
    storage_key: str
    source_identifier: str | None
    size_bytes: int
    media_kind: str = 'photo'
    """``video`` for a registered video: its file is the video's own, never a still."""


async def totals(session: AsyncSession, project: uuid.UUID, photo_keys: Iterable[int]) -> Totals:
    """How many of the photos are not in the trash and how many bytes their originals hold."""
    row = (
        await session.execute(_TOTALS, {'project': project, 'keys': sorted(set(photo_keys))})
    ).one()
    return Totals(int(row.n), int(row.size_bytes))


async def capture_order(
    session: AsyncSession, project: uuid.UUID, photo_keys: Iterable[int]
) -> list[OrderedPhoto]:
    """The photos of the set that are not in the trash, oldest capture first (undated last, then by key)."""
    rows = await session.execute(_ORDER, {'project': project, 'keys': sorted(set(photo_keys))})
    return [OrderedPhoto(r.photo_key, int(r.size_bytes)) for r in rows]


async def photo_files(
    session: AsyncSession, project: uuid.UUID, photo_keys: Iterable[int]
) -> dict[int, PhotoFile]:
    """The file facts of the photos, by photo key."""
    rows = await session.execute(_FILES, {'project': project, 'keys': sorted(set(photo_keys))})
    return {r.photo_key: PhotoFile(**r._mapping) for r in rows}


def library_zip_jobs_stmt(project: uuid.UUID) -> Select[*tuple[Any, ...]]:
    """The export zip jobs of a library (``ix_jobs_project_recent`` by library and kind)."""
    return select(Job.id).where(Job.project_id == project, Job.kind == 'library_zip')


async def library_zip_jobs(session: AsyncSession, project: uuid.UUID) -> list[uuid.UUID]:
    """The ids of the library's export zip jobs (their files are named by the id)."""
    return list((await session.execute(library_zip_jobs_stmt(project))).scalars())
