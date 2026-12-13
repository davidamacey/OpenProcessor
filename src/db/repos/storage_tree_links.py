"""The statements of the readable tree of uploaded originals (``storage_tree_links``).

Every function takes a session inside ``project_tx`` (or the job's ``ctx.session()``) and never commits.
Each statement is a module constant so the plan test (T1) reads the text the code sends.

* ``FACTS_SQL``: the next photos of the uploads by photo key with what the layout reads (capture date,
  camera, an album) and the link each already has, over ``ix_photos_project_photo`` and the primary keys.
* ``HOLDERS_SQL``: which photo holds each of a list of paths, over ``uq_storage_tree_links_link_path``.
* ``STALE_SQL``: the links written under another layout, by path, over the same unique index.
* ``UPSERT_SQL``, ``FORGET_SQL``: write and delete rows by photo key or path. The upsert joins the photos
  ``FOR KEY SHARE``: an erasure holds them ``FOR UPDATE``, so it either commits first (the photo is gone, no row
  is written, the caller removes the link it made) or reads the row and removes the link itself.
* ``PATHS_OF_SQL``: the links of the photos an erasure chunk is about to delete, by primary key.
* ``LINKS_COUNT_SQL``, ``UPLOADS_COUNT_SQL``: the two figures of the screen; the second is an index-only
  range count of ``ix_photos_storage_key_c`` (a folder is a prefix of ``storage_key`` under ``COLLATE "C"``).
* ``LAST_BUILT_SQL``: the newest finished build, over ``ix_jobs_project_recent``.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, Boolean, Integer, Text, bindparam, text

from src.domain.storage_keys import STORE_ROOT


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

UPLOADED_FROM = f'{STORE_ROOT}/'
UPLOADED_BELOW = f'{STORE_ROOT}0'
"""``[store/, store0)`` holds exactly the keys that start with ``store/`` (``0`` follows ``/``)."""

FACTS_SQL = text(
    """SELECT p.photo_key, p.storage_key, p.source_identifier, p.image_id, ps.taken_local,
       NULLIF(btrim(concat_ws(' ', pc.camera_make, pc.camera_model)), '') AS camera,
       CASE WHEN :album THEN (
         SELECT es.name FROM membership_state ms
         JOIN entity_state es ON es.entity_key = ms.entity_key AND es.kind = 'album'
         WHERE ms.project_id = :p AND ms.subject_kind = 'photo' AND ms.subject_key = p.photo_key
         ORDER BY ms.entity_key LIMIT 1) END AS album,
       l.link_path, l.template_rev
FROM photos p
LEFT JOIN photo_state ps ON ps.photo_key = p.photo_key
LEFT JOIN photo_capture pc ON pc.photo_key = p.photo_key
LEFT JOIN storage_tree_links l ON l.photo_key = p.photo_key
WHERE p.project_id = :p AND p.photo_key > :after AND p.storage_key LIKE :uploads
ORDER BY p.photo_key LIMIT :n"""
).bindparams(bindparam('album', type_=Boolean()))
HOLDERS_SQL = text(
    'SELECT link_path, photo_key FROM storage_tree_links '
    'WHERE project_id = :p AND link_path = ANY(:paths)'
).bindparams(bindparam('paths', type_=ARRAY(Text())))
STALE_SQL = text(
    'SELECT link_path FROM storage_tree_links '
    'WHERE project_id = :p AND template_rev <> :rev AND link_path > :after '
    'ORDER BY link_path LIMIT :n'
)
# upsert kept as written: written_at moves on every write, which the unchanged-row guard would skip
UPSERT_SQL = text(
    'WITH held AS (SELECT t.k, t.path FROM unnest(:keys, :paths) AS t(k, path) '
    'JOIN photos ph ON ph.photo_key = t.k AND ph.project_id = :p ORDER BY t.k FOR KEY SHARE OF ph) '
    'INSERT INTO storage_tree_links (photo_key, project_id, link_path, template_rev) '
    'SELECT k, :p, path, :rev FROM held '
    'ON CONFLICT (photo_key) DO UPDATE SET link_path = EXCLUDED.link_path, '
    'template_rev = EXCLUDED.template_rev, written_at = now() RETURNING photo_key'
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())), bindparam('paths', type_=ARRAY(Text())))
FORGET_SQL = text(
    'DELETE FROM storage_tree_links WHERE project_id = :p AND link_path = ANY(:paths)'
).bindparams(bindparam('paths', type_=ARRAY(Text())))
PATHS_OF_SQL = text(
    'SELECT link_path FROM storage_tree_links '
    'WHERE project_id = :p AND photo_key = ANY(:keys) ORDER BY link_path'
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))
LINKS_COUNT_SQL = text(
    'SELECT count(*) FROM storage_tree_links WHERE project_id = :p AND template_rev = :rev'
).bindparams(bindparam('rev', type_=Integer()))
UPLOADS_COUNT_SQL = text(
    'SELECT count(*) FROM photos WHERE project_id = :p '
    'AND storage_key COLLATE "C" >= :low AND storage_key COLLATE "C" < :high'
)
LAST_BUILT_SQL = text(
    'SELECT finished_at FROM jobs WHERE project_id = :p AND kind = :kind '
    "AND status IN ('completed', 'completed_with_errors') ORDER BY created_at DESC LIMIT 1"
)


@dataclass(frozen=True)
class FactsRow:
    """One uploaded photo with what the layout reads and the link it has now (``None``: none)."""

    photo_key: int
    storage_key: str
    source_identifier: str | None
    image_id: uuid.UUID
    taken_local: dt.datetime | None
    camera: str | None
    album: str | None
    link_path: str | None
    template_rev: int | None


async def facts_page(
    session: AsyncSession, project: uuid.UUID, after: int, limit: int, *, album: bool
) -> list[FactsRow]:
    """The next ``limit`` uploaded photos above ``after``; the album is read only when the layout uses it."""
    rows = await session.execute(
        FACTS_SQL,
        {'p': project, 'after': after, 'n': limit, 'album': album, 'uploads': f'{UPLOADED_FROM}%'},
    )
    return [FactsRow(**r._mapping) for r in rows]


async def holders(
    session: AsyncSession, project: uuid.UUID, paths: Sequence[str]
) -> dict[str, int]:
    """Path to the photo key whose link holds it, for the paths that are held."""
    rows = await session.execute(HOLDERS_SQL, {'p': project, 'paths': sorted(set(paths))})
    return {r.link_path: r.photo_key for r in rows}


async def stale_paths(
    session: AsyncSession, project: uuid.UUID, rev: int, after: str, limit: int
) -> list[str]:
    """The next ``limit`` link paths above ``after`` written under another layout than ``rev``."""
    rows = await session.execute(STALE_SQL, {'p': project, 'rev': rev, 'after': after, 'n': limit})
    return [r.link_path for r in rows]


async def upsert(
    session: AsyncSession, project: uuid.UUID, rev: int, links: Sequence[tuple[int, str]]
) -> list[int]:
    """Record each ``(photo key, path)`` under layout ``rev``, replacing the photo's earlier row.
    The keys written: a photo erased meanwhile gets no row and is not in the answer."""
    if not links:
        return []
    rows = await session.execute(
        UPSERT_SQL,
        {
            'p': project,
            'rev': rev,
            'keys': [k for k, _ in links],
            'paths': [p for _, p in links],
        },
    )
    return [r.photo_key for r in rows]


async def forget(session: AsyncSession, project: uuid.UUID, paths: Sequence[str]) -> None:
    """Delete the rows that hold ``paths``."""
    if paths:
        await session.execute(FORGET_SQL, {'p': project, 'paths': list(paths)})


async def paths_of(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> list[str]:
    """The link paths of the photos (an erasure reads them before the rows go)."""
    if not photo_keys:
        return []
    rows = await session.execute(PATHS_OF_SQL, {'p': project, 'keys': sorted(set(photo_keys))})
    return [r.link_path for r in rows]


async def links_count(session: AsyncSession, project: uuid.UUID, rev: int) -> int:
    row = await session.execute(LINKS_COUNT_SQL, {'p': project, 'rev': rev})
    return int(row.scalar_one())


async def uploads_count(session: AsyncSession, project: uuid.UUID) -> int:
    row = await session.execute(
        UPLOADS_COUNT_SQL, {'p': project, 'low': UPLOADED_FROM, 'high': UPLOADED_BELOW}
    )
    return int(row.scalar_one())


async def last_built(session: AsyncSession, project: uuid.UUID, kind: str) -> dt.datetime | None:
    row = await session.execute(LAST_BUILT_SQL, {'p': project, 'kind': kind})
    found = row.first()
    return None if found is None else found.finished_at
