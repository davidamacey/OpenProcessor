"""Reads of the probe's, the scorers' and the projection's result tables (lane S8b).

Every function takes a session already inside ``project_tx``; SQL is fixed text with every value
bound. The probe's candidates and the scorers' pools are read by set (one statement per page or
chunk), never per item, and by the key each result table is written on (``item_key``).

* :func:`probe_candidates` pages the items the probe scores by ``item_key`` (the primary key of
  ``item_state``), with the photo's ``storage_key`` the file is opened by.
* :func:`probe_scored_crop_ids` is the ``probe_scored`` pool: ``probe_predictions`` joined to
  ``item_state`` by its primary key (``ix_probe_predictions_entropy`` leads with the project).
* :func:`scored_counts` counts ``item_scores`` per kind on ``ix_item_scores_score``.
* :func:`projection_points` reads ``item_projections`` through ``ix_item_projections_project_id``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import text

from src.db.queries.item_filter.cluster import SERVING_PARTITION
from src.domain.derived_keys import cache_key
from src.domain.item_geometry import crop_revision
from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter import FilterSql


@dataclass(frozen=True)
class ProbeCandidate:
    """One item the probe scores: its key, its photo, its box and the class it carries."""

    item_key: int
    crop_id: str
    image_id: str
    storage_key: str
    bbox: tuple[float, float, float, float]
    class_name: str | None
    class_id: int | None = None


@dataclass(frozen=True)
class ProbeSignal:
    """What the mistakenness scorer reads of one item: the probe's answer and the item's class."""

    probe_class: str
    confidence: float
    margin: float
    class_name: str | None
    probe_class_id: int | None = None
    class_id: int | None = None


@dataclass(frozen=True)
class ProjectionPoint:
    crop_id: str
    x: float
    y: float
    cluster_uid: str | None
    class_name: str | None
    class_source: str | None
    matched: bool
    cache_key: str
    revision: int


_CANDIDATES = (
    'SELECT s.item_key, i.crop_id, ph.image_id, ph.storage_key, s.bbox, c.name AS class_name, '
    's.class_id '
    'FROM item_state s JOIN items i ON i.item_key = s.item_key '
    'JOIN photos ph ON ph.photo_key = s.photo_key '
    'LEFT JOIN project_classes c ON c.project_id = s.project_id AND c.class_id = s.class_id '
    'WHERE s.project_id = :project AND NOT s.holdout AND s.item_key > :after {skip} '
    'ORDER BY s.item_key LIMIT :limit'
)
_ALREADY_PROBED = (
    'AND NOT EXISTS (SELECT 1 FROM probe_predictions pp '
    'WHERE pp.item_key = s.item_key AND pp.analyser_id = :skip)'
)
_COUNT_CANDIDATES = (
    'SELECT count(*) FROM item_state s WHERE s.project_id = :project AND NOT s.holdout {skip}'
)


async def probe_candidates(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    after: int,
    limit: int,
    skip_analyser: int | None = None,
) -> list[ProbeCandidate]:
    """The next ``limit`` items after ``after`` (an ``item_key``) the probe scores: every
    non-holdout item, minus those ``skip_analyser`` already answered (a resume)."""
    sql = _CANDIDATES.format(skip='' if skip_analyser is None else _ALREADY_PROBED)
    params: dict[str, Any] = {'project': project_id, 'after': after, 'limit': limit}
    if skip_analyser is not None:
        params['skip'] = skip_analyser
    rows = (await session.execute(text(sql), params)).all()  # nosec B608  constant fragments
    return [
        ProbeCandidate(
            r.item_key,
            to_wire(r.crop_id),
            to_wire(r.image_id),
            r.storage_key,
            (float(r.bbox[0]), float(r.bbox[1]), float(r.bbox[2]), float(r.bbox[3])),
            r.class_name,
            r.class_id,
        )
        for r in rows
    ]


async def count_probe_candidates(
    session: AsyncSession, project_id: uuid.UUID, *, skip_analyser: int | None = None
) -> int:
    """How many items :func:`probe_candidates` would page through."""
    sql = _COUNT_CANDIDATES.format(skip='' if skip_analyser is None else _ALREADY_PROBED)
    params: dict[str, Any] = {'project': project_id}
    if skip_analyser is not None:
        params['skip'] = skip_analyser
    return int((await session.execute(text(sql), params)).scalar_one())  # nosec B608


_PROBE_SCORED = text(
    'SELECT i.crop_id FROM probe_predictions pp JOIN item_state s ON s.item_key = pp.item_key '
    'JOIN items i ON i.item_key = pp.item_key '
    'WHERE pp.project_id = :project AND s.project_id = :project AND i.project_id = :project '
    'AND pp.class_name IS NOT NULL '
    'AND NOT s.holdout AND NOT s.excluded AND NOT s.class_validated ORDER BY pp.item_key'
)


async def probe_scored_crop_ids(session: AsyncSession, project_id: uuid.UUID) -> list[str]:
    """The ``probe_scored`` pool, ids only: every item the probe names a class for, minus the frozen
    holdout, the excluded items and the human-validated ones (a person owns those labels, so an
    automated pass never audits them). The whole pool: a silent partial pool would under-audit.

    A sweep by design, bounded by the project: every table names it (``items`` and ``item_state`` as
    well as ``probe_predictions``), because under the row policy's ``OR`` of two ``InitPlan`` values
    a table with no project predicate is read whole, every other project's rows included
    (https://www.postgresql.org/docs/18/ddl-rowsecurity.html)."""
    rows = await session.execute(_PROBE_SCORED, {'project': project_id})
    return [to_wire(r.crop_id) for r in rows]


_SIGNALS = text(
    'SELECT i.crop_id, pp.class_name AS probe_class, pp.confidence, pp.margin, c.name AS class_name, '
    'pp.class_id_hint AS probe_class_id, s.class_id '
    'FROM items i JOIN probe_predictions pp ON pp.item_key = i.item_key '
    'JOIN item_state s ON s.item_key = i.item_key '
    'LEFT JOIN project_classes c ON c.project_id = s.project_id AND c.class_id = s.class_id '
    'WHERE i.project_id = :project AND i.crop_id = ANY(CAST(:ids AS uuid[]))'
)


async def probe_signals(
    session: AsyncSession, project_id: uuid.UUID, crop_ids: Sequence[str]
) -> dict[str, ProbeSignal]:
    """The probe's class, confidence and margin and the item's own class, by wire id; an item the
    probe gave no class, confidence or margin is left out (absence is not agreement)."""
    from src.domain.wire_ids import to_uuid

    rows = await session.execute(
        _SIGNALS, {'project': project_id, 'ids': [to_uuid(c) for c in crop_ids]}
    )
    return {
        to_wire(r.crop_id): ProbeSignal(
            r.probe_class,
            float(r.confidence),
            float(r.margin),
            r.class_name,
            r.probe_class_id,
            r.class_id,
        )
        for r in rows
        if r.probe_class is not None and r.confidence is not None and r.margin is not None
    }


_SCORED_COUNTS = text(
    'SELECT kind, count(*) AS n FROM item_scores WHERE project_id = :project GROUP BY kind'
)


async def scored_counts(session: AsyncSession, project_id: uuid.UUID) -> dict[str, int]:
    """Items holding a score, per score kind."""
    rows = await session.execute(_SCORED_COUNTS, {'project': project_id})
    return {r.kind: int(r.n) for r in rows}


_POINTS = (
    'SELECT p.item_key, i.crop_id, p.x, p.y, m.cluster_uid, c.name AS class_name, s.class_source, '
    '({matched}) AS matched, s.bbox, ph.content_sha256, ph.imohash '
    'FROM item_projections p JOIN item_state s ON s.item_key = p.item_key '
    'JOIN items i ON i.item_key = p.item_key '
    'JOIN photos ph ON ph.photo_key = s.photo_key '
    'LEFT JOIN project_classes c ON c.project_id = s.project_id AND c.class_id = s.class_id '
    'LEFT JOIN cluster_memberships m ON m.partition_id = {partition} '
    'AND m.subject_key = p.item_key '
    'WHERE p.project_id = :flt_project AND NOT s.holdout ORDER BY p.item_key LIMIT :limit'
)


async def projection_points(
    session: AsyncSession, project_id: uuid.UUID, where: FilterSql, *, limit: int
) -> list[ProjectionPoint]:
    """Up to ``limit`` points of the scatter (every non-holdout item with coordinates), each marked
    ``matched`` when it also satisfies the item filter ``where``: the points the filter leaves out
    are served, not dropped (drawn dimmed)."""
    sql = _POINTS.format(matched=where.where or 'true', partition=SERVING_PARTITION)
    rows = await session.execute(
        text(sql),  # nosec B608  constant fragments and bound names; the filter binds its values
        {**where.params, 'flt_project': project_id, 'limit': limit},
    )
    return [
        ProjectionPoint(
            to_wire(r.crop_id),
            float(r.x),
            float(r.y),
            None if r.cluster_uid is None else str(r.cluster_uid),
            r.class_name,
            r.class_source,
            bool(r.matched),
            cache_key(r.content_sha256, r.imohash),
            crop_revision(r.bbox),
        )
        for r in rows
    ]
