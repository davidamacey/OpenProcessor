"""The reads behind the zip export: how many photos and bytes a chunk of a selection holds, the
capture order of the photos of a zip, and the file facts of one slice of it.

Every function takes a session inside ``project_tx`` and never commits. All three are set reads on
the photo key (``photos`` and ``photo_state`` primary keys, ``= ANY(:keys)``): never a query per photo.
A trashed photo is left out of all three, as the sidecar export leaves it out.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, bindparam, text


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable

    from sqlalchemy.ext.asyncio import AsyncSession

# photos_pkey and photo_state_pkey on the photo keys.
_TOTALS = text(
    """SELECT count(*) AS n, coalesce(sum(p.size_bytes), 0)::bigint AS size_bytes
FROM photos p JOIN photo_state ps ON ps.photo_key = p.photo_key
WHERE p.photo_key = ANY(:keys) AND ps.trashed_at IS NULL"""
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))
_ORDER = text(
    """SELECT p.photo_key, p.size_bytes
FROM photos p JOIN photo_state ps ON ps.photo_key = p.photo_key
WHERE p.photo_key = ANY(:keys) AND ps.trashed_at IS NULL
ORDER BY ps.taken_utc NULLS LAST, p.photo_key"""
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))
_FILES = text(
    """SELECT p.photo_key, p.image_id, p.storage_key, p.source_identifier, p.size_bytes
FROM photos p
WHERE p.photo_key = ANY(:keys)"""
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


async def totals(session: AsyncSession, photo_keys: Iterable[int]) -> Totals:
    """How many of the photos are not in the trash and how many bytes their originals hold."""
    row = (await session.execute(_TOTALS, {'keys': sorted(set(photo_keys))})).one()
    return Totals(int(row.n), int(row.size_bytes))


async def capture_order(session: AsyncSession, photo_keys: Iterable[int]) -> list[OrderedPhoto]:
    """The photos of the set that are not in the trash, oldest capture first (undated last, then by key)."""
    rows = await session.execute(_ORDER, {'keys': sorted(set(photo_keys))})
    return [OrderedPhoto(r.photo_key, int(r.size_bytes)) for r in rows]


async def photo_files(session: AsyncSession, photo_keys: Iterable[int]) -> dict[int, PhotoFile]:
    """The file facts of the photos, by photo key."""
    rows = await session.execute(_FILES, {'keys': sorted(set(photo_keys))})
    return {r.photo_key: PhotoFile(**r._mapping) for r in rows}
