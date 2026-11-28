"""Reads and the one lock of the clean-up page and its merge (chapter 9, lane L-CU).

Statements, with the index each one reads (the plans are ``tests/db/test_cleanup_plans.py``, run as the
application role):

- ``category_totals`` (CU1 near copies, CU2 utility, CU4 blurry): the photos the one query builder keeps
  for the category's filter, stopped at the list cap, with their bytes summed over the same rows
  (``photos`` by its primary key). The builder's own conjuncts choose the index: ``pk_photo_state`` and the
  stacks probes for CU1, ``ix_membership_state_subject`` for CU2, ``ix_photo_signals_blur`` for CU4.
- ``large_video_totals`` (CU3): ``ix_library_videos_size (project_id, size_bytes DESC) WHERE trashed_at IS
  NULL``, stopped at the cap.
- ``duplicate_files_page`` and ``duplicate_files_totals``: the project's folder sources, their files by
  ``ix_ingest_source_files_image (source_id, image_id)``, each file's photo by ``uq_photos_image_id``
  (``image_id`` of the file row is the 32 hex digits of the batch answer; PostgreSQL reads that form as a
  uuid, https://www.postgresql.org/docs/18/datatype-uuid.html, so the cast sits on the file's side and the
  photo is an index probe). A file repeats a stored photo when its path is not the photo's own: the
  photo's ``source/<root>/<path>`` key is made absolute with the roots the caller passes.
- ``near_copy_groups``: the groups of the run in the order of ``ix_near_dup_groups_run`` that hold a photo
  the category keeps (``ix_near_dup_members_group`` joined to ``photo_state`` by its primary key).
- ``groups_of_lineages``: ``ix_near_dup_groups_lineage``, members by ``ix_near_dup_members_group``.
- ``lock_group``: the group's row by its primary key, ``FOR UPDATE SKIP LOCKED``.
- ``keys_kept``, ``member_marks``, ``member_collections``: by ``pk_photo_state``, ``photos`` primary key
  and ``ix_membership_state_subject``.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import text

from src.db.queries.totals import rows_in_budget
from src.db.repos.library_statistics import FOLDER_PREFIX, UPLOADED_PREFIX


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

VERSION_SEP = '\x1f'
"""Between a folder file's path and its version in ``ingest_source_files.file_key``."""


@dataclass(frozen=True)
class Totals:
    """A category's count (stopped at the cap) and the bytes of the same rows. ``unknown`` when the read
    ran over its budget (``n`` and the bytes then mean nothing)."""

    n: int
    bytes: int
    uploaded: int
    folders: int
    unknown: bool = False


_UNKNOWN = Totals(0, 0, 0, 0, unknown=True)

_SUMS = (
    'SELECT count(*) AS n, COALESCE(sum(t.size_bytes), 0)::bigint AS bytes, '
    'COALESCE(sum(t.size_bytes) FILTER (WHERE t.k LIKE :cu_up), 0)::bigint AS uploaded, '
    'COALESCE(sum(t.size_bytes) FILTER (WHERE t.k LIKE :cu_fold), 0)::bigint AS folders FROM ({inner}) t'
)


def _totals(rows: list[Any] | None) -> Totals:
    if rows is None:
        return _UNKNOWN
    r = rows[0]
    return Totals(int(r.n), int(r.bytes), int(r.uploaded), int(r.folders))


def _prefixes() -> dict[str, str]:
    return {'cu_up': f'{UPLOADED_PREFIX}%', 'cu_fold': f'{FOLDER_PREFIX}%'}


async def category_totals(
    session: AsyncSession,
    where: Sequence[str],
    params: Mapping[str, Any],
    *,
    cap: int,
    budget_ms: int,
    joins: str = '',
) -> Totals:
    """CU1, CU2, CU4: the photos ``where`` keeps (the builder's conjuncts over ``photo_state s``), at most
    ``cap`` of them, and their bytes: all, uploaded originals, folder originals."""
    joined = f' {joins}' if joins else ''
    inner = (
        f'SELECT p.size_bytes, p.storage_key AS k FROM photo_state s{joined} '  # nosec B608  constant fragments; values are bound
        f'JOIN photos p ON p.photo_key = s.photo_key WHERE {" AND ".join(where)} LIMIT :cu_cap'
    )
    statement = text(_SUMS.format(inner=inner))
    bound = {**params, **_prefixes(), 'cu_cap': cap}
    return _totals(await rows_in_budget(session, statement, bound, budget_ms))


_VIDEOS = text(
    _SUMS.format(
        inner='SELECT size_bytes, path AS k FROM library_videos WHERE project_id = :project '
        'AND trashed_at IS NULL AND size_bytes > :min_bytes ORDER BY size_bytes DESC LIMIT :cu_cap'
    )
)


async def large_video_totals(
    session: AsyncSession, project: uuid.UUID, *, min_bytes: int, cap: int, budget_ms: int
) -> Totals:
    """CU3: the videos not in the trash larger than ``min_bytes``, largest first, at most ``cap``."""
    bound = {'project': project, 'min_bytes': min_bytes, 'cu_cap': cap, **_prefixes()}
    return _totals(await rows_in_budget(session, _VIDEOS, bound, budget_ms))


# --- files on the folders that repeat a stored photo ----------------------------------------

_DUPLICATES = (
    'SELECT f.source_id, f.image_id AS file_image, f.file_key, src.name AS source_name, '  # nosec B608  constant fragments; values are bound
    "src.config->>'path' AS source_path, p.image_id, p.size_bytes "
    'FROM ingest_sources src JOIN ingest_source_files f ON f.source_id = src.id '
    'JOIN photos p ON p.image_id = CAST(f.image_id AS uuid) AND p.project_id = src.project_id '
    "WHERE src.project_id = :project AND src.kind = 'folder' AND f.image_id IS NOT NULL "
    "AND f.status = 'done' "
    'AND split_part(f.file_key, :sep, 1) IS DISTINCT FROM ('
    'SELECT r.dir || substr(p.storage_key, length(r.key) + 1) '
    'FROM unnest(CAST(:root_keys AS text[]), CAST(:root_dirs AS text[])) AS r(key, dir) '
    'WHERE starts_with(p.storage_key, r.key)){after} '
    'ORDER BY f.source_id, f.image_id, f.file_key'
)
_AFTER = ' AND (f.source_id, f.image_id, f.file_key) > (:a_source, :a_image, :a_file)'


@dataclass(frozen=True)
class DuplicateRow:
    source_id: uuid.UUID
    file_image: str
    file_key: str
    source_name: str
    source_path: str | None
    image_id: uuid.UUID
    size_bytes: int


def _roots(roots: Mapping[str, str]) -> dict[str, list[str]]:
    """``source/<name>/`` key prefix -> the root's folder with a trailing slash, as two arrays."""
    keys = [f'{FOLDER_PREFIX}{name}/' for name in roots]
    dirs = [f'{folder.rstrip("/")}/' for folder in roots.values()]
    return {'root_keys': keys, 'root_dirs': dirs}


async def duplicate_files_page(
    session: AsyncSession,
    project: uuid.UUID,
    roots: Mapping[str, str],
    after: tuple[uuid.UUID, str, str] | None,
    limit: int,
) -> list[DuplicateRow]:
    """A page of the project's watched files that repeat a photo stored from another file, in the order
    of ``ix_ingest_source_files_image`` and the file key, after ``after``."""
    bound: dict[str, Any] = {'project': project, 'sep': VERSION_SEP, 'lim': limit, **_roots(roots)}
    if after is not None:
        bound |= {'a_source': after[0], 'a_image': after[1], 'a_file': after[2]}
    sql = _DUPLICATES.format(after=_AFTER if after is not None else '') + ' LIMIT :lim'
    found = await session.execute(text(sql), bound)
    return [DuplicateRow(*r) for r in found]


async def duplicate_files_totals(
    session: AsyncSession, project: uuid.UUID, roots: Mapping[str, str], *, cap: int, budget_ms: int
) -> Totals:
    """How many such files (at most ``cap``) and the bytes they repeat. They are never trashed, so the
    uploaded and folder sums are 0."""
    inner = _DUPLICATES.format(after='') + ' LIMIT :cu_cap'
    statement = text(
        'SELECT count(*) AS n, COALESCE(sum(t.size_bytes), 0)::bigint AS bytes, '  # nosec B608  constant fragments
        f'0::bigint AS uploaded, 0::bigint AS folders FROM ({inner}) t'
    )
    bound = {'project': project, 'sep': VERSION_SEP, 'cu_cap': cap, **_roots(roots)}
    return _totals(await rows_in_budget(session, statement, bound, budget_ms))


__all__ = [
    'DuplicateRow',
    'Totals',
    'category_totals',
    'duplicate_files_page',
    'duplicate_files_totals',
    'large_video_totals',
]
