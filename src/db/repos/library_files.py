"""The files of one photo (``photo_files``) and the member files found with no photo (``orphan_files``).

Every function takes a session inside ``project_tx`` and never commits. Photos are found by their
storage key (``ix_photos_storage_key``: ``project_id``, ``storage_key``; more than one photo can hold a key, so a
read answers a list per key), the photo's own rows by its key (the primary keys of ``photo_capture`` and
``photo_files``), the orphans by their unique key.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import Select, delete, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.db.models.gallery import PhotoFile
from src.db.models.library import LibraryVideo, OrphanFile
from src.db.models.photos import Photo, PhotoCapture
from src.db.repos.upserts import any_of
from src.domain.video_codec import FACT_COLUMNS, VideoFacts, facts_of_row
from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

PAGE = 500


@dataclass(frozen=True)
class NewPhotoFile:
    """One member of a photo. ``recipe`` is the parsed edit recipe of a ``recipe`` member."""

    photo_key: int
    role: str
    storage_key: str
    size_bytes: int
    content_sha256: bytes | None = None
    recipe: dict[str, Any] | None = None


@dataclass(frozen=True)
class NewOrphan:
    """A member with no photo; ``orphan_key`` is set on a row read back."""

    role: str
    storage_key: str
    size_bytes: int
    orphan_key: int | None = None


@dataclass(frozen=True)
class VideoAt:
    """A registered video as the pairing reads it: its photo, its file and its capture."""

    photo_key: int
    content_key: str
    size_bytes: int
    capture: dict[str, Any] | None
    facts: VideoFacts
    tracks_reader: str | None


@dataclass(frozen=True)
class StoredAtKey:
    """A photo as the storage-key probe reads it: what the path identity rule and the refresh decide on. ``image_id``
    is the wire id (32 hex digits); ``source_version`` is ``<mtime_ns>:<size>`` of the file the content came from
    (``None``: unknown)."""

    photo_key: int
    image_id: str
    content_sha256: bytes | None
    source_version: str | None
    source_state: str
    media_kind: str
    width: int
    height: int
    frame: int
    created_at: dt.datetime


STORED_COLUMNS = (
    Photo.photo_key,
    Photo.image_id,
    Photo.content_sha256,
    Photo.source_version,
    Photo.source_state,
    Photo.media_kind,
    Photo.width,
    Photo.height,
    Photo.frame,
    Photo.created_at,
)
"""The columns of :class:`StoredAtKey`, in its field order; the refresh's re-read selects the same ones."""


def stored_of_row(row: Any) -> StoredAtKey:
    """A :class:`StoredAtKey` from a row of :data:`STORED_COLUMNS`."""
    return StoredAtKey(
        row.photo_key,
        to_wire(row.image_id),
        None if row.content_sha256 is None else bytes(row.content_sha256),
        row.source_version,
        row.source_state,
        row.media_kind,
        row.width,
        row.height,
        row.frame,
        row.created_at,
    )


def stored_at_keys_statement(
    project_id: uuid.UUID, storage_keys: Sequence[str]
) -> Select[*tuple[Any, ...]]:
    """The photos of these storage keys, the key first, then the photo columns, in key order
    (``ix_photos_storage_key``: the project and key range, ``photo_key`` ordered within a key)."""
    return (
        select(Photo.storage_key, *STORED_COLUMNS)
        .where(Photo.project_id == project_id, any_of(Photo.storage_key, storage_keys))
        .order_by(Photo.storage_key, Photo.photo_key)
    )


async def stored_at_keys(
    session: AsyncSession, project_id: uuid.UUID, storage_keys: Sequence[str]
) -> dict[str, list[StoredAtKey]]:
    """The photos of each storage key, lowest ``photo_key`` first, present or not (the caller decides what a
    ``missing`` one means); a key with no photo is absent. One read for the whole batch."""
    if not storage_keys:
        return {}
    found: dict[str, list[StoredAtKey]] = {}
    for row in await session.execute(stored_at_keys_statement(project_id, storage_keys)):
        found.setdefault(row.storage_key, []).append(stored_of_row(row))
    return found


async def taken_local_of(
    session: AsyncSession, photo_keys: Sequence[int]
) -> dict[int, dt.datetime | None]:
    """``photo_capture.taken_local`` of each photo that has a capture row (its primary key)."""
    if not photo_keys:
        return {}
    rows = await session.execute(
        select(PhotoCapture.photo_key, PhotoCapture.taken_local).where(
            any_of(PhotoCapture.photo_key, photo_keys)
        )
    )
    return {r.photo_key: r.taken_local for r in rows}


async def content_identifiers_of(
    session: AsyncSession, photo_keys: Sequence[int]
) -> dict[int, str]:
    """``photo_capture.content_identifier`` of each photo that has one (the primary key); a photo with none
    is absent."""
    if not photo_keys:
        return {}
    rows = await session.execute(
        select(PhotoCapture.photo_key, PhotoCapture.content_identifier).where(
            any_of(PhotoCapture.photo_key, photo_keys), PhotoCapture.content_identifier.is_not(None)
        )
    )
    return {r.photo_key: r.content_identifier for r in rows}


async def upsert_photo_files(
    session: AsyncSession, project_id: uuid.UUID, rows: Sequence[NewPhotoFile]
) -> None:
    """Record the members; one already there is brought up to date (its size, its recipe, present)."""
    if not rows:
        return
    # upsert kept as written: source_state goes back to present on every write although it is not a column of the rows
    insert = pg_insert(PhotoFile).values([{'project_id': project_id, **r.__dict__} for r in rows])
    await session.execute(
        insert.on_conflict_do_update(
            index_elements=['photo_key', 'role', 'storage_key'],
            set_={
                'size_bytes': insert.excluded.size_bytes,
                'recipe': insert.excluded.recipe,
                'source_state': 'present',
            },
        )
    )


async def insert_orphans(
    session: AsyncSession, project_id: uuid.UUID, rows: Sequence[NewOrphan]
) -> None:
    """Record members with no photo; one already there is left as it was."""
    if not rows:
        return
    await session.execute(
        pg_insert(OrphanFile)
        .values(
            [
                {
                    'project_id': project_id,
                    'role': r.role,
                    'storage_key': r.storage_key,
                    'size_bytes': r.size_bytes,
                }
                for r in rows
            ]
        )
        .on_conflict_do_nothing(constraint='uq_orphan_files_storage_key')
    )


async def delete_orphans(
    session: AsyncSession, project_id: uuid.UUID, storage_keys: Sequence[str]
) -> None:
    """The orphan rows of members that now have a photo (``uq_orphan_files_storage_key``)."""
    if storage_keys:
        await session.execute(
            delete(OrphanFile).where(
                OrphanFile.project_id == project_id, any_of(OrphanFile.storage_key, storage_keys)
            )
        )


async def orphans_page(
    session: AsyncSession, project_id: uuid.UUID, after_orphan_key: int, limit: int = PAGE
) -> list[NewOrphan]:
    """The next orphans by ``orphan_key``, with their key: a walk over every orphan of the project."""
    rows = await session.execute(
        select(
            OrphanFile.orphan_key, OrphanFile.role, OrphanFile.storage_key, OrphanFile.size_bytes
        )
        .where(OrphanFile.project_id == project_id, OrphanFile.orphan_key > after_orphan_key)
        .order_by(OrphanFile.orphan_key)
        .limit(limit)
    )
    return [NewOrphan(r.role, r.storage_key, r.size_bytes, r.orphan_key) for r in rows]


async def orphan_sizes(
    session: AsyncSession, project_id: uuid.UUID, storage_keys: Sequence[str]
) -> dict[str, int]:
    """``{storage_key: size_bytes}`` of the orphans among these files (``uq_orphan_files_storage_key``)."""
    if not storage_keys:
        return {}
    rows = await session.execute(
        select(OrphanFile.storage_key, OrphanFile.size_bytes).where(
            OrphanFile.project_id == project_id, any_of(OrphanFile.storage_key, storage_keys)
        )
    )
    return {r.storage_key: r.size_bytes for r in rows}


async def member_sizes(
    session: AsyncSession, photo_keys: Sequence[int], storage_keys: Sequence[str]
) -> dict[str, int]:
    """``{storage_key: size_bytes}`` of these files among the members of these photos: the primary
    key of ``photo_files`` (``photo_key`` leads), the storage key a filter within each photo."""
    if not photo_keys or not storage_keys:
        return {}
    rows = await session.execute(
        select(PhotoFile.storage_key, PhotoFile.size_bytes).where(
            any_of(PhotoFile.photo_key, photo_keys), any_of(PhotoFile.storage_key, storage_keys)
        )
    )
    return {r.storage_key: r.size_bytes for r in rows}


async def photos_after(
    session: AsyncSession,
    project_id: uuid.UUID,
    after_photo_key: int,
    *,
    key_prefix: str,
    limit: int = PAGE,
) -> list[tuple[int, str]]:
    """The next photos by key whose storage key starts with ``key_prefix`` (a source's folder), as
    ``(photo_key, storage_key)``: ``ix_photos_project_photo`` in key order, the prefix and the kind
    (a video is never the still a clip or an edit belongs to) filters."""
    rows = await session.execute(
        select(Photo.photo_key, Photo.storage_key)
        .where(
            Photo.project_id == project_id,
            Photo.photo_key > after_photo_key,
            func.starts_with(Photo.storage_key, key_prefix),
            Photo.media_kind == 'photo',
        )
        .order_by(Photo.photo_key)
        .limit(limit)
    )
    return [(r.photo_key, r.storage_key) for r in rows]


async def videos_by_content_key(
    session: AsyncSession, project_id: uuid.UUID, content_keys: Sequence[str]
) -> list[VideoAt]:
    """The video rows of these files (``uq_library_videos_content_key``), with their stream facts."""
    if not content_keys:
        return []
    rows = await session.execute(
        select(
            LibraryVideo.photo_key,
            LibraryVideo.content_key,
            LibraryVideo.capture,
            LibraryVideo.tracks_reader,
            *(getattr(LibraryVideo, name) for name in FACT_COLUMNS),
        ).where(
            LibraryVideo.project_id == project_id, any_of(LibraryVideo.content_key, content_keys)
        )
    )
    return [
        VideoAt(
            r.photo_key,
            r.content_key,
            r.size_bytes,
            r.capture,
            facts_of_row(r._mapping),
            r.tracks_reader,
        )
        for r in rows
    ]
