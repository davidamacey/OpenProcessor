"""Reads and the one lock of the clean-up page and its merge (chapter 9, lane L-CU).

Statements, with the index each one reads (the plans are ``tests/db/test_cleanup_plans.py``, run as the
application role):

- ``category_totals`` (CU1 near copies, CU2 utility, CU4 blurry): the photos the one query builder keeps
  for the category's filter, stopped at the list cap, with their bytes summed over the same rows
  (``photos`` by its primary key). The builder's own conjuncts choose the index: ``pk_photo_state`` and the
  stacks probes for CU1, ``ix_membership_state_subject`` for CU2, ``ix_photo_signals_blur`` for CU4.
- ``large_video_totals`` (CU3): ``ix_library_videos_size (project_id, size_bytes DESC)`` read in size order,
  each video's trash read from its photo by ``pk_photo_state`` (a video is a photo, chapter 14) in a lateral
  probe, which PostgreSQL does not turn into a join that reads every library's ``photo_state``, stopped at
  the cap.
- ``duplicate_files_page`` and ``duplicate_files_totals``: the project's folder sources, their files by
  ``ix_ingest_source_files_image (source_id, image_id)``, each file's photo by ``uq_photos_image_id``
  (``image_id`` of the file row is the 32 hex digits of the batch answer; PostgreSQL reads that form as a
  uuid, https://www.postgresql.org/docs/18/datatype-uuid.html). The cast and the probe are lateral subqueries
  with a ``LIMIT 1``: a qual with the cast in it cannot be an index condition under row-level security
  (``uuid_in`` is not leakproof), but the value the cast gives can, and the probe is not flattened into a
  hash join of every photo of the library before the page's ``LIMIT``. A file repeats a stored photo when its
  path is not the photo's own: the photo's ``source/<root>/<path>`` key is made absolute with the roots the
  caller passes.
- ``near_copy_groups``: the groups of the run in the order of ``ix_near_dup_groups_run`` that hold a photo
  the category keeps (``ix_near_dup_members_group`` joined to ``photo_state`` by its primary key).
- ``groups_of_lineages``: the run's groups with these lineage ids by ``ix_near_dup_groups_run``, the members of
  each by ``ix_near_dup_members_group`` (a lateral aggregate).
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
from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    import datetime as dt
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
        inner='SELECT v.size_bytes, v.path AS k FROM library_videos v '
        'JOIN LATERAL (SELECT 1 FROM photo_state s WHERE s.photo_key = v.photo_key '
        'AND s.trashed_at IS NULL LIMIT 1) alive ON TRUE WHERE v.project_id = :project '
        'AND v.size_bytes > :min_bytes '
        'ORDER BY v.size_bytes DESC LIMIT :cu_cap'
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
    'CROSS JOIN LATERAL (SELECT CAST(f.image_id AS uuid) AS u LIMIT 1) cf '
    'JOIN LATERAL (SELECT p0.image_id, p0.size_bytes, p0.storage_key FROM photos p0 '
    'WHERE p0.project_id = src.project_id AND p0.image_id = cf.u LIMIT 1) p ON TRUE '
    "WHERE src.project_id = :project AND src.kind = 'folder' AND f.image_id IS NOT NULL "
    "AND f.status = 'done' "
    'AND split_part(f.file_key, :sep, 1) IS DISTINCT FROM ('
    'SELECT r.dir || substr(p.storage_key, length(r.key) + 1) '
    'FROM unnest(CAST(:root_keys AS text[]), CAST(:root_dirs AS text[])) AS r(key, dir) '
    'WHERE starts_with(p.storage_key, r.key)){after} '
    'ORDER BY f.source_id, f.image_id, f.file_key'
)
_AFTER = (
    ' AND (f.source_id, f.image_id) >= (:a_source, :a_image)'
    ' AND ((f.source_id, f.image_id) > (:a_source, :a_image) OR f.file_key > :a_file)'
)
"""The keyset after a file, as ``a >= :a AND (a > :a OR b > :b)`` over the index's own columns: the first
condition is the range of ``ix_ingest_source_files_image`` (which does not hold ``file_key``), the second the
exact position inside it. One row comparison over all three ordering columns is not used: its estimate was a
single row, which made a sequential scan of every file the cheapest plan whatever the page size, where the
range's estimate lets the ``LIMIT`` stop the index scan early."""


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


# --- the merge's reads ----------------------------------------------------------------------


@dataclass(frozen=True)
class MergeGroup:
    group_id: uuid.UUID
    lineage_id: uuid.UUID
    reason: str
    has_holdout: bool
    members: tuple[int, ...]


async def near_copy_groups(
    session: AsyncSession,
    project: uuid.UUID,
    run_id: uuid.UUID,
    where: Sequence[str],
    params: Mapping[str, Any],
    after: tuple[int, uuid.UUID] | None,
    limit: int,
) -> list[tuple[int, uuid.UUID]]:
    """``(member_count, lineage_id)`` of up to ``limit`` groups of the run, largest first after ``after``,
    that hold a photo ``where`` keeps (the near-copy category's conjuncts). The probe is a lateral subquery with a
    ``LIMIT 1``, which PostgreSQL does not flatten (an ``EXISTS`` it turns into a semi-join of every member of
    the run, which reads the whole run before the ``LIMIT``): the groups are walked in the order of
    ``ix_near_dup_groups_run`` and each is probed through its members, so the page stops at ``limit`` groups
    (https://www.postgresql.org/docs/18/queries-table-expressions.html#QUERIES-LATERAL)."""
    keyset = ''
    bound: dict[str, Any] = {**params, 'cu_project': project, 'cu_run': run_id, 'cu_lim': limit}
    if after is not None:
        keyset = (
            'AND (g.member_count < :cu_mc OR (g.member_count = :cu_mc AND g.lineage_id > :cu_lid)) '
        )
        bound |= {'cu_mc': after[0], 'cu_lid': after[1]}
    sql = (
        'SELECT g.member_count, g.lineage_id FROM near_dup_groups g '  # nosec B608  constant fragments; values are bound
        'JOIN LATERAL (SELECT 1 FROM near_dup_members nm JOIN photo_state s ON s.photo_key = nm.member_id '
        f'WHERE nm.group_id = g.id AND {" AND ".join(where)} LIMIT 1) kept ON TRUE '
        f"WHERE g.project_id = :cu_project AND g.run_id = :cu_run AND g.purpose = 'dedup' {keyset}"
        'ORDER BY g.member_count DESC, g.lineage_id LIMIT :cu_lim'
    )
    return [(int(r[0]), r[1]) for r in await session.execute(text(sql), bound)]


_GROUPS = text(
    'SELECT g.id, g.lineage_id, g.reason, g.has_holdout, m.members FROM near_dup_groups g '
    'CROSS JOIN LATERAL (SELECT array_agg(nm.member_id ORDER BY nm.member_id) AS members '
    'FROM near_dup_members nm WHERE nm.group_id = g.id) m '
    "WHERE g.project_id = :project AND g.run_id = :run AND g.purpose = 'dedup' "
    'AND g.lineage_id = ANY(:lineages) AND m.members IS NOT NULL ORDER BY g.lineage_id'
)
"""The groups of at most 200 lineages, each with its members: the members of one group are read through
``ix_near_dup_members_group`` for each group found (a lateral aggregate is not flattened into a join of the
whole table of members)."""


async def groups_of_lineages(
    session: AsyncSession, project: uuid.UUID, run_id: uuid.UUID, lineages: Sequence[uuid.UUID]
) -> list[MergeGroup]:
    """The run's groups with these lineage ids (the stacks' wire ids), each with its members."""
    if not lineages:
        return []
    found = await session.execute(
        _GROUPS, {'project': project, 'run': run_id, 'lineages': list(lineages)}
    )
    return [MergeGroup(r[0], r[1], r[2], bool(r[3]), tuple(int(k) for k in r[4])) for r in found]


_LOCK = text(
    'SELECT id FROM near_dup_groups WHERE id = :g AND project_id = :project FOR UPDATE SKIP LOCKED'
)


async def lock_group(session: AsyncSession, project: uuid.UUID, group_id: uuid.UUID) -> bool:
    """Take the group's row for this transaction; ``False`` when another transaction holds it (or the
    group is gone): the stack is ``locked``
    (https://www.postgresql.org/docs/18/sql-select.html#SQL-FOR-UPDATE-SHARE)."""
    return (await session.execute(_LOCK, {'g': group_id, 'project': project})).first() is not None


async def keys_kept(
    session: AsyncSession,
    project: uuid.UUID,
    keys: Sequence[int],
    where: Sequence[str],
    params: Mapping[str, Any],
) -> set[int]:
    """The photos among ``keys`` that ``where`` (a list's conjuncts over ``photo_state s``) keeps."""
    if not keys:
        return set()
    sql = (
        'SELECT s.photo_key FROM photo_state s '  # nosec B608  constant fragments; values are bound
        f'WHERE s.project_id = :cu_project AND s.photo_key = ANY(:cu_keys) AND {" AND ".join(where)}'
    )
    found = await session.execute(
        text(sql), {**params, 'cu_project': project, 'cu_keys': list(keys)}
    )
    return {int(r[0]) for r in found}


@dataclass(frozen=True)
class Marks:
    photo_key: int
    image_id: uuid.UUID
    taken: dt.datetime | None
    favourite: bool
    caption: str | None
    lat: float | None
    lon: float | None
    pick: str


_MARKS = text(
    'SELECT s.photo_key, p.image_id, s.taken_local, s.favourite, s.caption, s.lat, s.lon, s.pick '
    'FROM photo_state s JOIN photos p ON p.photo_key = s.photo_key '
    'WHERE s.project_id = :project AND s.photo_key = ANY(:keys)'
)


async def member_marks(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int]
) -> dict[int, Marks]:
    """What the merge reads of each photo: its wire id, capture time, favourite, caption, place, pick."""
    if not keys:
        return {}
    found = await session.execute(_MARKS, {'project': project, 'keys': list(keys)})
    return {int(r[0]): Marks(int(r[0]), *r[1:]) for r in found}


_COLLECTIONS = text(
    'SELECT m.subject_key, m.entity_key FROM membership_state m '
    'JOIN entity_state es ON es.entity_key = m.entity_key '
    "WHERE m.project_id = :project AND m.subject_kind = 'photo' AND m.subject_key = ANY(:keys) "
    "AND es.kind IN ('keyword', 'album') AND es.merged_into IS NULL AND es.state = 'active'"
)


async def member_collections(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int]
) -> dict[int, frozenset[int]]:
    """The albums and keywords of each photo (a person's edges and those read from its file)."""
    if not keys:
        return {}
    found = await session.execute(_COLLECTIONS, {'project': project, 'keys': list(keys)})
    out: dict[int, set[int]] = {}
    for photo, entity in found:
        out.setdefault(int(photo), set()).add(int(entity))
    return {k: frozenset(v) for k, v in out.items()}


_CHANGED_AFTER = text(
    'SELECT p.source_identifier, p.image_id FROM photos p WHERE p.project_id = :project '
    "AND p.photo_key IN (SELECT c.photo_key FROM claims c WHERE c.op_id = :op AND c.kind <> 'withdraw' "
    'AND c.photo_key IS NOT NULL) '
    "AND EXISTS (SELECT 1 FROM claims l WHERE l.photo_key = p.photo_key AND l.actor_kind = 'human' "
    "AND l.kind <> 'withdraw' AND l.op_id IS DISTINCT FROM :op "
    'AND l.claim_id > (SELECT max(m.claim_id) FROM claims m WHERE m.op_id = :op '
    'AND m.photo_key = p.photo_key) '
    'AND NOT EXISTS (SELECT 1 FROM claims w WHERE w.withdraws_claim_id = l.claim_id)) '
    'ORDER BY p.photo_key LIMIT :n'
)


async def changed_after(
    session: AsyncSession, project: uuid.UUID, op_id: uuid.UUID, limit: int
) -> list[str]:
    """The names (file name, else the wire id) of up to ``limit`` photos the operation wrote about and a
    person has written about since, by photo key: a live human claim of another operation newer than the
    operation's last claim on the photo."""
    rows = await session.execute(_CHANGED_AFTER, {'project': project, 'op': op_id, 'n': limit})
    return [r.source_identifier or to_wire(r.image_id) for r in rows]


__all__ = [
    'DuplicateRow',
    'Marks',
    'MergeGroup',
    'Totals',
    'category_totals',
    'changed_after',
    'duplicate_files_page',
    'duplicate_files_totals',
    'groups_of_lineages',
    'keys_kept',
    'large_video_totals',
    'lock_group',
    'member_collections',
    'member_marks',
    'near_copy_groups',
]
