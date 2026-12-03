"""The statements of the storage bars: the bytes of a library's originals by the place they lie and the
kind they are. Only the statistics job runs them (the walk of the derived files is the store's, not a row).

Every function takes a session already inside the project's transaction.

* ``ORIGINALS_SQL``: the photos and videos (``photos.media_kind``) over ``ix_photos_project_photo``, and the
  motion files of Live Photos over ``ix_photo_files_project_id``; each grouped by the first two parts of
  its ``storage_key`` (``store/...``, or ``source/<root name>/...``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from sqlalchemy import text


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

ORIGINALS_SQL = text(
    "SELECT split_part(storage_key, '/', 1) AS area, "
    "CASE WHEN split_part(storage_key, '/', 1) = 'source' THEN split_part(storage_key, '/', 2) "
    "ELSE '' END AS name, "
    "CASE media_kind WHEN 'video' THEN 'videos' ELSE 'photos' END AS kind, "
    'COALESCE(sum(size_bytes), 0)::bigint AS bytes '
    'FROM photos WHERE project_id = :project GROUP BY 1, 2, 3 '
    'UNION ALL '
    "SELECT split_part(storage_key, '/', 1), "
    "CASE WHEN split_part(storage_key, '/', 1) = 'source' THEN split_part(storage_key, '/', 2) "
    "ELSE '' END, 'live_clips', COALESCE(sum(size_bytes), 0)::bigint "
    "FROM photo_files WHERE project_id = :project AND role = 'motion' AND source_state = 'present' "
    'GROUP BY 1, 2'
)


class OriginalBytes(NamedTuple):
    """Bytes of one kind of original in one place: ``area`` is ``store`` or ``source`` (``name`` the
    watched folder's root name), ``kind`` a ``StorageKind`` of the originals."""

    area: str
    name: str
    kind: str
    bytes: int


async def originals_bytes(session: AsyncSession, project: uuid.UUID) -> list[OriginalBytes]:
    rows = await session.execute(ORIGINALS_SQL, {'project': project})
    return [OriginalBytes(r.area, r.name, r.kind, int(r.bytes)) for r in rows]
