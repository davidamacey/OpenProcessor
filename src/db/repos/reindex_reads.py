"""What the re-index job reads from the record to fill an embedding space's table (15c slice S3, I10).

A run visits the subjects of one target in key order, a page at a time (keyset on the subject key,
never ``OFFSET``): the items of ``item_state`` for an item space, the live boxes of ``box_state`` for a
box space, the photos for a frame space. Each page row carries what the engine needs to embed it (the
photo's stored key and content, the box) and the revision the vector will be stored against. A
backfill keeps the subjects with no vector yet through ``NOT EXISTS`` on the vector table's primary
key. Every function takes a session inside ``project_tx``; the vector table name is checked here
(:func:`src.db.vector_names.checked_table`) before it reaches a statement.

The statements and the index each uses (plan-tested in ``tests/db/test_reindex_reads.py``):

* items: primary key of ``item_state`` (range ``item_key > :after``), ``photos`` primary key per row;
* boxes: ``ix_box_state_box_key`` (partial, ``box_key > :after`` implies its predicate), ``item_state``
  and ``photos`` primary keys per row;
* frames: ``photos`` primary key;
* a backfill's ``NOT EXISTS``: the vector table's primary key;
* totals: the summaries ``sum_items_now``, ``sum_box_now``, ``sum_photos_now`` (15b row 78).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import text

from src.config.region_state import RegionStatus
from src.db.vector_ddl import SCHEMA
from src.db.vector_names import checked_table, index_name
from src.domain.embedding_spaces import ANALYSIS_TARGETS, Target
from src.domain.item_geometry import crop_revision
from src.domain.storage_keys import make_key


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

#: Box states whose boxes get a vector (the accepted and the false-positive boxes).
EMBEDDED_BOX_STATES: tuple[str, ...] = ('accepted', RegionStatus.FALSE_POSITIVE.value)

_PHOTO_COLUMNS = (
    'p.storage_key AS storage_key, p.size_bytes AS size_bytes, '
    "encode(p.imohash, 'hex') AS imohash, encode(p.content_sha256, 'hex') AS content_sha256"
)
_ITEM_SELECT = (
    'SELECT s.item_key AS key, s.bbox AS bbox, '  # nosec B608  fixed fragments
    f'{_PHOTO_COLUMNS} FROM item_state s JOIN photos p ON p.photo_key = s.photo_key'
)
_BOX_SELECT = (
    'SELECT bs.box_key AS key, bs.bbox AS bbox, s.region_revision AS input_rev, '  # nosec B608  fixed fragments
    f'{_PHOTO_COLUMNS} FROM box_state bs JOIN item_state s ON s.item_key = bs.item_key '
    'JOIN photos p ON p.photo_key = s.photo_key'
)
_FRAME_SELECT = f'SELECT p.photo_key AS key, NULL::real[] AS bbox, 0 AS input_rev, {_PHOTO_COLUMNS} FROM photos p'  # nosec B608  fixed fragments
_BOX_LIVE = 'bs.state = ANY(CAST(:states AS text[]))'
# A video's file is never embedded as a still: its poster vector is written by its own analysis (fact 15).
_FRAME_STILL = "p.media_kind = 'photo'"


@dataclass(frozen=True)
class ReadDoc:
    """A subject to embed: its key, its box (none for a frame), the revision its vector is stored
    against and where its photo is (``content_sha256`` is ``None`` for a photo not hashed yet)."""

    key: int
    bbox: tuple[float, ...] | None
    input_rev: int
    storage_key: str
    size_bytes: int
    imohash: str
    content_sha256: str | None


def _doc(row: object, target: Target) -> ReadDoc:
    r = row._mapping  # type: ignore[attr-defined]  # a Row
    box = r['bbox']
    bbox = None if box is None else tuple(float(v) for v in box)
    return ReadDoc(
        key=int(r['key']),
        bbox=bbox,
        input_rev=(crop_revision(bbox) if target is Target.ITEM and bbox else int(r['input_rev'])),
        storage_key=make_key(*r['storage_key'].split('/')),
        size_bytes=int(r['size_bytes']),
        imohash=r['imohash'],
        content_sha256=r['content_sha256'],
    )


def _shape(target: Target) -> tuple[str, str, str]:
    """``(select, key column, project column)`` of a target's subjects."""
    if target is Target.ITEM:
        return _ITEM_SELECT, 's.item_key', 's.project_id'
    if target is Target.BOX:
        return _BOX_SELECT, 'bs.box_key', 'bs.project_id'
    if target is Target.FRAME:
        return _FRAME_SELECT, 'p.photo_key', 'p.project_id'
    msg = f'a space of target {target.value} is not filled from the record'
    raise ValueError(msg)


def _live(target: Target) -> list[str]:
    """The conjuncts that keep a target's subjects to the ones that get a vector of their own."""
    if target is Target.BOX:
        return [_BOX_LIVE]
    if target is Target.FRAME:
        return [_FRAME_STILL]
    return []


def page_sql(target: Target, table: str, *, missing_only: bool, skip_gapped: bool = False) -> str:
    """The keyset page of a target's subjects after ``:after`` (``:limit`` rows, key order).

    ``skip_gapped`` (with ``missing_only``) also leaves out a subject that has a ``vector_gaps`` row in the space
    ``:space`` (``pk_vector_gaps``): its absence is on record, either intended (``not_selected``) or tried and failed
    (``failed``), and a later attempt waits for its input to change (a refresh deletes the photo's gaps)."""
    select, key, project = _shape(target)
    parts = [f'{project} = :project', f'{key} > :after', *_live(target)]
    if missing_only:
        parts.append(
            f'NOT EXISTS (SELECT 1 FROM {checked_table(table)} v WHERE v.subject_key = {key})'  # nosec B608
        )
        if skip_gapped:
            parts.append(
                f'NOT EXISTS (SELECT 1 FROM vector_gaps g WHERE g.space_id = :space AND g.subject_key = {key})'  # nosec B608
            )
    return f'{select} WHERE {" AND ".join(parts)} ORDER BY {key} LIMIT :limit'  # nosec B608  fixed parts


def by_keys_sql(target: Target) -> str:
    """The subjects named by ``:keys`` (the sample of the verify step)."""
    select, key, project = _shape(target)
    parts = [f'{project} = :project', f'{key} = ANY(CAST(:keys AS bigint[]))', *_live(target)]
    return f'{select} WHERE {" AND ".join(parts)} ORDER BY {key}'  # nosec B608  fixed parts


def _params(project_id: uuid.UUID, target: Target) -> dict[str, object]:
    params: dict[str, object] = {'project': project_id}
    if target is Target.BOX:
        params['states'] = list(EMBEDDED_BOX_STATES)
    return params


async def page_docs(
    session: AsyncSession,
    project_id: uuid.UUID,
    target: Target,
    table: str,
    *,
    after: int,
    limit: int,
    missing_only: bool,
    skip_gapped_in: uuid.UUID | None = None,
) -> list[ReadDoc]:
    """Up to ``limit`` subjects with a key above ``after``, in key order. ``skip_gapped_in`` is the id of the space
    whose ``vector_gaps`` rows leave a subject out (see :func:`page_sql`)."""
    if target in ANALYSIS_TARGETS:
        return []
    params = {**_params(project_id, target), 'after': after, 'limit': limit}
    if skip_gapped_in is not None:
        params['space'] = skip_gapped_in
    rows = await session.execute(
        text(
            page_sql(
                target, table, missing_only=missing_only, skip_gapped=skip_gapped_in is not None
            )
        ),
        params,
    )
    return [_doc(r, target) for r in rows]


async def docs_by_keys(
    session: AsyncSession, project_id: uuid.UUID, target: Target, keys: Sequence[int]
) -> list[ReadDoc]:
    """The subjects among ``keys`` that exist and would be embedded, in key order."""
    if not keys or target in ANALYSIS_TARGETS:
        return []
    rows = await session.execute(
        text(by_keys_sql(target)), {**_params(project_id, target), 'keys': sorted(set(keys))}
    )
    return [_doc(r, target) for r in rows]


def total_sql(target: Target) -> str:
    """The subjects of a target counted from the summaries (no scan of the record)."""
    if target is Target.ITEM:
        return 'SELECT coalesce(sum(n), 0) FROM sum_items_now WHERE project_id = :project'
    if target is Target.BOX:
        return (
            'SELECT coalesce(sum(n), 0) FROM sum_box_now WHERE project_id = :project '
            'AND state = ANY(CAST(:states AS text[]))'
        )
    if target is Target.FRAME:
        # the page visits stills only: take the project's videos (``ix_library_videos_recent``) off the total
        return (
            'SELECT greatest(coalesce(sum(n), 0) - (SELECT count(*) FROM library_videos v '
            'WHERE v.project_id = :project AND v.photo_key IS NOT NULL), 0) '
            'FROM sum_photos_now WHERE project_id = :project'
        )
    msg = f'a space of target {target.value} is not filled from the record'
    raise ValueError(msg)


async def count_subjects(session: AsyncSession, project_id: uuid.UUID, target: Target) -> int:
    """How many subjects a full build of ``target`` visits (summary totals, P3). A video-frame space has
    none: the sampled frame is not kept, so its vectors are written by the analysis, never rebuilt here."""
    if target in ANALYSIS_TARGETS:
        return 0
    found = await session.execute(text(total_sql(target)), _params(project_id, target))
    return int(found.scalar_one())


async def count_stored(session: AsyncSession, table: str) -> int:
    """The vectors in the table (a count over its primary key, once per run, at its end)."""
    found = await session.execute(text(f'SELECT count(*) FROM {checked_table(table)}'))  # nosec B608
    return int(found.scalar_one())


INDEX_STATES_SQL = (
    'SELECT t.name, GREATEST(COALESCE(c.reltuples, 0), 0)::bigint AS rows, '
    'i.indexrelid IS NOT NULL AS has_index, COALESCE(i.indisvalid AND i.indisready, false) AS valid '
    'FROM unnest(CAST(:tables AS text[]), CAST(:indexes AS text[])) AS t(name, index_name) '
    'LEFT JOIN pg_class c ON c.oid = to_regclass(t.name) '
    'LEFT JOIN pg_index i ON i.indexrelid = to_regclass(t.index_name) AND i.indrelid = c.oid'
)


@dataclass(frozen=True)
class TableIndexState:
    """What the catalogue says of one vector table: the planner's row estimate and its ``vchordrq`` index."""

    rows: int
    has_index: bool
    valid: bool


async def index_states(session: AsyncSession, tables: Sequence[str]) -> dict[str, TableIndexState]:
    """The row estimate (``pg_class.reltuples``, kept by VACUUM, ANALYZE and CREATE INDEX; 0 for a table never
    analysed or missing) and the index state of each table (``pg_index.indisvalid``/``indisready`` of the
    index named by :func:`src.db.vector_names.index_name`), in one catalogue read."""
    names = [checked_table(t) for t in tables]
    found = await session.execute(
        text(INDEX_STATES_SQL),
        {'tables': names, 'indexes': [f'{SCHEMA}.{index_name(t)}' for t in names]},
    )
    return {
        str(r.name): TableIndexState(int(r.rows), bool(r.has_index), bool(r.valid)) for r in found
    }


async def sample_keys(session: AsyncSession, table: str, size: int, *, percent: float) -> list[int]:
    """Up to ``size`` stored subjects, drawn by ``TABLESAMPLE SYSTEM`` (a page sample, no sort of the table)."""
    rows = await session.execute(
        text(
            'SELECT subject_key FROM '  # nosec B608  checked name
            f'{checked_table(table)} TABLESAMPLE SYSTEM (CAST(:percent AS double precision)) LIMIT :size'
        ),
        {'percent': percent, 'size': size},
    )
    return [int(r.subject_key) for r in rows]


async def stored_texts(session: AsyncSession, table: str, keys: Sequence[int]) -> dict[int, str]:
    """The stored vectors of ``keys`` in pgvector's text form, by primary key."""
    if not keys:
        return {}
    rows = await session.execute(
        text(
            'SELECT subject_key, CAST(embedding AS text) AS embedding FROM '  # nosec B608  checked name
            f'{checked_table(table)} WHERE subject_key = ANY(CAST(:keys AS bigint[]))'
        ),
        {'keys': sorted(set(keys))},
    )
    return {int(r.subject_key): r.embedding for r in rows}


def revisions_sql(target: Target) -> str:
    """The revision each of ``:keys`` stands at now (a key not returned is gone): the guard a write
    checks so a vector computed from a box that moved since is not stored. An item has no stored
    revision: its row gives the box and :func:`current_revisions` takes the token of it."""
    if target is Target.ITEM:
        return (
            'SELECT s.item_key AS key, s.bbox AS bbox FROM item_state s '
            'WHERE s.project_id = :project AND s.item_key = ANY(CAST(:keys AS bigint[]))'
        )
    if target is Target.BOX:
        return (
            'SELECT bs.box_key AS key, s.region_revision AS input_rev FROM box_state bs '  # nosec B608  fixed fragments
            'JOIN item_state s ON s.item_key = bs.item_key '
            f'WHERE bs.project_id = :project AND bs.box_key = ANY(CAST(:keys AS bigint[])) AND {_BOX_LIVE}'
        )
    if target is Target.FRAME:
        return (
            'SELECT p.photo_key AS key, 0 AS input_rev FROM photos p '
            'WHERE p.project_id = :project AND p.photo_key = ANY(CAST(:keys AS bigint[]))'
        )
    msg = f'a space of target {target.value} is not filled from the record'
    raise ValueError(msg)


async def current_revisions(
    session: AsyncSession, project_id: uuid.UUID, target: Target, keys: Sequence[int]
) -> dict[int, int]:
    """``{key: revision now}`` of the subjects among ``keys`` that still exist."""
    if not keys or target in ANALYSIS_TARGETS:
        return {}
    rows = await session.execute(
        text(revisions_sql(target)), {**_params(project_id, target), 'keys': sorted(set(keys))}
    )
    if target is Target.ITEM:
        return {int(r.key): crop_revision(r.bbox) for r in rows}
    return {int(r.key): int(r.input_rev) for r in rows}


async def item_keys_of_boxes(
    session: AsyncSession, project_id: uuid.UUID, box_keys: Sequence[int]
) -> list[int]:
    """The items the boxes belong to, in key order (the rows a box write locks first)."""
    if not box_keys:
        return []
    rows = await session.execute(
        text(
            'SELECT DISTINCT item_key FROM box_state WHERE project_id = :project '
            'AND box_key = ANY(CAST(:keys AS bigint[])) ORDER BY item_key'
        ),
        {'project': project_id, 'keys': sorted(set(box_keys))},
    )
    return [int(r.item_key) for r in rows]
