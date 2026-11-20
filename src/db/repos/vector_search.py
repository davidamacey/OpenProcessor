"""The SQL of a filtered vector search over one space's table (15a section 6.4, plan 15 section 7).

Every function takes a session already inside ``project_tx`` and reads under the project's row
security; the project predicate is written out as well. The filter is an ``item_state`` predicate
(:func:`src.db.queries.item_filter.item_filter_sql`, alias ``s``), so a search is a join of the
space's table with ``item_state`` (an item space) or with ``box_state`` and ``item_state`` (a box
space, whose rows are keyed by ``box_key``). The query vector travels as pgvector text
(:func:`src.db.repos.vectors.vector_literal`). A table name reaches a statement only through
:func:`src.db.vector_names.checked_table`; values are always bound.

Three reads, picked by :func:`src.services.vector_index.paths.choose_path`:

* :func:`count_filtered`: how many subjects the filter keeps, capped (the path choice);
* :func:`search_exact`: the filtered rows read by their key and sorted by distance (a materialised
  step keeps the planner off the HNSW order, so the answer is exact);
* :func:`search_indexed`: ``ORDER BY embedding <=> q LIMIT n`` over the join, so the space's HNSW
  index serves it, with ``hnsw.ef_search``, ``hnsw.iterative_scan`` and ``hnsw.max_scan_tuples`` set
  for the transaction (https://github.com/pgvector/pgvector, "Filtering", "Iterative Index Scans").

The distance is cosine (``halfvec_cosine_ops``); a score is ``1 - distance``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from sqlalchemy import text

from src.db.vector_names import checked_table
from src.domain.embedding_spaces import Target


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence
    from typing import Any

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class ScanSettings:
    """The ``hnsw.*`` settings of one index search (set for the transaction)."""

    ef_search: int
    iterative_scan: str
    max_scan_tuples: int


_ITEM_FROM = 'item_state s'
_BOX_FROM = 'box_state bs JOIN item_state s ON s.item_key = bs.item_key'
_PROJECT = 's.project_id = :search_project'


@dataclass(frozen=True)
class Hit:
    """One ranked subject: the item it belongs to, its cosine distance and, in a box space, the
    box that matched and whether its vector was made from an older region revision."""

    item_key: int
    distance: float
    box_id: str | None = None
    stale: bool | None = None

    @property
    def score(self) -> float:
        return 1.0 - self.distance


class Reader(Protocol):
    """The shape :func:`search_exact` and :func:`search_indexed` share."""

    async def __call__(
        self,
        session: AsyncSession,
        project_id: uuid.UUID,
        *,
        target: Target,
        table: str,
        vector: str,
        where: str,
        params: Mapping[str, object],
        excluded_key: int | None,
        limit: int,
    ) -> list[Hit]: ...


@dataclass(frozen=True)
class Subject:
    """What a ``crop_id`` (and a ``box_id``) names: the keys a stored vector is read by."""

    item_key: int
    box_key: int | None


def _from(target: Target) -> tuple[str, str]:
    """The ``FROM`` clause of a target's subjects and the column of the table's ``subject_key``."""
    if target is Target.ITEM:
        return _ITEM_FROM, 's.item_key'
    if target is Target.BOX:
        return _BOX_FROM, 'bs.box_key'
    msg = f'a search reads an item or a box space, not {target.value}'
    raise ValueError(msg)


def _where(where: str, exclude: str | None) -> str:
    parts = [_PROJECT, where]
    if exclude:
        parts.append(exclude)
    return ' AND '.join(p for p in parts if p)


def _exclusion(target: Target, *, excluded_key: int | None) -> tuple[str | None, dict[str, Any]]:
    """Drop the query's own subject: the item (item space) or the query box (box space)."""
    if excluded_key is None:
        return None, {}
    column = 's.item_key' if target is Target.ITEM else 'bs.box_key'
    return f'{column} <> :search_excluded', {'search_excluded': excluded_key}


async def count_filtered(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    target: Target,
    table: str,
    where: str,
    params: Mapping[str, object],
    cap: int,
) -> int:
    """How many subjects of ``target`` the filter keeps that have a vector in ``table``, counting
    at most ``cap`` (a ``LIMIT`` inside the count, so a large scope is not counted in full)."""
    source, subject = _from(target)
    vec = checked_table(table)
    row = await session.execute(
        text(
            'SELECT count(*) FROM (SELECT 1 '  # nosec B608  validated name, bound values
            f'FROM {source} WHERE {_where(where, None)} '
            f'AND EXISTS (SELECT 1 FROM {vec} v WHERE v.subject_key = {subject}) '
            'LIMIT :search_cap) c'
        ),
        {**params, 'search_project': project_id, 'search_cap': cap},
    )
    return int(row.scalar_one())


async def count_unembedded(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    target: Target,
    table: str,
    where: str,
    params: Mapping[str, object],
    cap: int,
) -> int:
    """The in-scope subjects the space cannot search (no vector in ``table``), counting at most ``cap``."""
    source, subject = _from(target)
    vec = checked_table(table)
    row = await session.execute(
        text(
            'SELECT count(*) FROM (SELECT 1 '  # nosec B608  validated name, bound values
            f'FROM {source} WHERE {_where(where, None)} '
            f'AND NOT EXISTS (SELECT 1 FROM {vec} v WHERE v.subject_key = {subject}) '
            'LIMIT :search_cap) c'
        ),
        {**params, 'search_project': project_id, 'search_cap': cap},
    )
    return int(row.scalar_one())


def _columns(target: Target) -> str:
    base = 's.item_key, v.embedding <=> CAST(:search_vector AS halfvec) AS d'
    if target is Target.ITEM:
        return base
    return f'{base}, bs.box_id, (v.input_rev <> s.region_revision) AS stale'


def _hits(rows: Sequence[Any], target: Target) -> list[Hit]:
    if target is Target.ITEM:
        return [Hit(int(r.item_key), float(r.d)) for r in rows]
    return [Hit(int(r.item_key), float(r.d), str(r.box_id), bool(r.stale)) for r in rows]


async def search_exact(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    target: Target,
    table: str,
    vector: str,
    where: str,
    params: Mapping[str, object],
    excluded_key: int | None,
    limit: int,
) -> list[Hit]:
    """The ``limit`` nearest subjects among the filtered rows, exact: the rows are read by the
    subject key, the distance is computed for each and the result is sorted."""
    source, subject = _from(target)
    vec = checked_table(table)
    exclude, extra = _exclusion(target, excluded_key=excluded_key)
    rows = await session.execute(
        text(
            'WITH cand AS MATERIALIZED ('  # nosec B608  validated name, bound values
            f'SELECT {_columns(target)} FROM {source} JOIN {vec} v ON v.subject_key = {subject} '
            f'WHERE {_where(where, exclude)}) '
            'SELECT * FROM cand ORDER BY d, item_key LIMIT :search_limit'
        ),
        {
            **params,
            **extra,
            'search_project': project_id,
            'search_vector': vector,
            'search_limit': limit,
        },
    )
    return _hits(rows.all(), target)


async def apply_scan_settings(session: AsyncSession, settings: ScanSettings) -> None:
    """Set the HNSW scan settings for the current transaction (``set_config(..., true)``)."""
    await session.execute(
        text(
            "SELECT set_config('hnsw.ef_search', :ef, true), "
            "set_config('hnsw.iterative_scan', :mode, true), "
            "set_config('hnsw.max_scan_tuples', :tuples, true)"
        ),
        {
            'ef': str(settings.ef_search),
            'mode': settings.iterative_scan,
            'tuples': str(settings.max_scan_tuples),
        },
    )


async def search_indexed(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    target: Target,
    table: str,
    vector: str,
    where: str,
    params: Mapping[str, object],
    excluded_key: int | None,
    limit: int,
) -> list[Hit]:
    """The ``limit`` nearest subjects by the space's HNSW index (an approximate answer), the filter
    applied to the index's candidates. Call :func:`apply_scan_settings` first in the transaction.

    A box space returns up to ``limit`` boxes; the caller keeps each item's best one."""
    source, subject = _from(target)
    vec = checked_table(table)
    exclude, extra = _exclusion(target, excluded_key=excluded_key)
    rows = await session.execute(
        text(
            f'SELECT {_columns(target)} '  # nosec B608  validated name, bound values
            f'FROM {source} JOIN {vec} v ON v.subject_key = {subject} '
            f'WHERE {_where(where, exclude)} '
            'ORDER BY v.embedding <=> CAST(:search_vector AS halfvec) LIMIT :search_limit'
        ),
        {
            **params,
            **extra,
            'search_project': project_id,
            'search_vector': vector,
            'search_limit': limit,
        },
    )
    return _hits(rows.all(), target)


async def subject_of(
    session: AsyncSession, project_id: uuid.UUID, crop_id: uuid.UUID, box_id: str | None
) -> Subject | None:
    """The item of ``crop_id`` and, with ``box_id``, the box key of that box (by
    ``uq_box_state_item_box``); ``None`` when the crop is not in the project. A box the item lacks
    gives ``box_key`` ``None`` with the item found (the caller tells the two refusals apart)."""
    row = (
        await session.execute(
            text(
                'SELECT s.item_key, '
                '(SELECT bs.box_key FROM box_state bs '
                ' WHERE bs.item_key = s.item_key AND bs.box_id = CAST(:box_id AS text)) AS box_key '
                'FROM item_state s WHERE s.project_id = :project AND s.crop_id = :crop'
            ),
            {'project': project_id, 'crop': crop_id, 'box_id': box_id},
        )
    ).one_or_none()
    if row is None:
        return None
    return Subject(int(row.item_key), None if row.box_key is None else int(row.box_key))


async def stored_vector(session: AsyncSession, table: str, subject_key: int) -> str | None:
    """The stored vector of a subject in pgvector text form, or ``None`` when it has none."""
    vec = checked_table(table)
    row = await session.execute(
        text(
            f'SELECT CAST(v.embedding AS text) FROM {vec} v '  # nosec B608  validated name
            'WHERE v.subject_key = :subject'
        ),
        {'subject': subject_key},
    )
    return row.scalar_one_or_none()
