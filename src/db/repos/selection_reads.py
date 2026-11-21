"""What a bulk selection names, read from the record (15b P3, P4): its ids and its summary.

Every function takes a session inside ``project_tx`` and a ``where`` over ``item_state s`` from
:func:`~src.db.queries.item_filter.item_filter_sql` (or :func:`ids_where` for explicit ids). The
summary statements run only after the caller counted the selection to its limit plus one, so they
read at most the limit's rows.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from sqlalchemy import text

from src.db.queries.item_filter import FilterSql
from src.domain.ingest_class_sources import LABEL_IMPORT_CLASS_SOURCE
from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

Sample = Literal['random', 'largest']

# The lock rule of ``src/clients/occ_locks.py`` as columns of the folded state, in two parts. The
# class half is the columns of ``fold_locks.is_locked_class``: a person or a validated import set the
# class, or the item is in the test holdout. A question about the class (a machine class writer's
# selection) asks only this half: a person's box does not lock the class. An item with no class
# source (nothing decided its class) is not locked, so each term is false rather than NULL: a
# ``NOT CLASS_LOCKED`` over a NULL would drop the item. ``LOCKED`` is the whole
# item lock: also a person's or an import's box (``geometry_source``) or a validated region set.
CLASS_LOCKED = (
    "(coalesce(s.class_source LIKE '%human%', false) "
    'OR coalesce(s.class_source = :sel_import AND s.class_validated, false) OR s.holdout)'
)
LOCKED = f"({CLASS_LOCKED} OR s.geometry_source IN ('human', 'import') OR s.region_validated)"
_FROM = 'item_state s'
_BASE = 's.project_id = :flt_project'


def ids_where(crop_ids: Sequence[uuid.UUID]) -> FilterSql:
    """The selection of explicit crop ids."""
    return FilterSql('s.crop_id = ANY(CAST(:sel_ids AS uuid[]))', {'sel_ids': list(crop_ids)})


def parse_crop_ids(crop_ids: Sequence[str]) -> list[uuid.UUID]:
    """The ids that are UUIDs, in order, without repeats; any other string names no item."""
    out: dict[uuid.UUID, None] = {}
    for raw in crop_ids:
        try:
            out[uuid.UUID(raw)] = None
        except ValueError:
            continue
    return list(out)


def _conditions(where: FilterSql) -> str:
    return ' AND '.join(c for c in (_BASE, where.where) if c)


async def selection_crop_ids(
    session: AsyncSession,
    project_id: uuid.UUID,
    where: FilterSql,
    *,
    limit: int,
    sample: Sample | None = None,
    seed: int = 0,
) -> list[str]:
    """Up to ``limit`` crop ids of the selection: the first in id order, the ``largest`` boxes
    (largest first), or a seeded ``random`` draw (the same draw for the same seed and ids)."""
    order = {
        None: 's.crop_id',
        'largest': 's.area DESC, s.crop_id',
        'random': "md5(s.crop_id::text || ':' || CAST(:sel_seed AS text)), s.crop_id",
    }[sample]
    # ``order`` is chosen from the three literals above, never from input.
    statement = text(
        f'SELECT s.crop_id FROM {_FROM} WHERE {_conditions(where)} '  # nosec B608  fixed fragments and bound values
        f'ORDER BY {order} LIMIT :sel_limit'
    )
    rows = await session.execute(
        statement,
        {**where.params, 'flt_project': project_id, 'sel_limit': limit, 'sel_seed': seed},
    )
    found = [to_wire(r.crop_id) for r in rows]
    return sorted(found) if sample == 'random' else found


async def proposal_crop_ids(
    session: AsyncSession, project_id: uuid.UUID, where: FilterSql, label: str, *, limit: int
) -> list[str]:
    """Up to ``limit`` crop ids of the new-class queue (``where``) whose open proposal is ``label``,
    in id order: the VLM's pending opinion for the name, read through ``ix_class_opinions_proposed``."""
    rows = await session.execute(
        text(
            f'SELECT s.crop_id FROM {_FROM} WHERE {_conditions(where)} '  # nosec B608  fixed fragments
            'AND EXISTS (SELECT 1 FROM class_opinions o WHERE o.project_id = s.project_id '
            "AND o.item_key = s.item_key AND o.outcome = 'new_class_pending' "
            'AND o.proposed_class = :sel_label) ORDER BY s.crop_id LIMIT :sel_limit'
        ),
        {**where.params, 'flt_project': project_id, 'sel_label': label, 'sel_limit': limit},
    )
    return [to_wire(r.crop_id) for r in rows]


@dataclass(frozen=True)
class SelectionAggregates:
    detections: int
    images: int
    locked: int
    in_holdout: int
    unlabeled: int
    located: int
    taken_from: dt.datetime | None
    taken_to: dt.datetime | None


async def selection_aggregates(
    session: AsyncSession, project_id: uuid.UUID, where: FilterSql
) -> SelectionAggregates:
    """One pass over the selection's items and their photos' capture rows."""
    row = (
        await session.execute(
            text(
                'SELECT count(*) AS detections, count(DISTINCT s.photo_key) AS images, '
                f'count(*) FILTER (WHERE {LOCKED}) AS locked, '
                'count(*) FILTER (WHERE s.holdout) AS in_holdout, '
                'count(*) FILTER (WHERE s.class_id IS NULL) AS unlabeled, '
                'count(DISTINCT s.photo_key) FILTER (WHERE pc.has_location) AS located, '
                'min(pc.taken_local) AS taken_from, max(pc.taken_local) AS taken_to '
                f'FROM {_FROM} LEFT JOIN photo_capture pc ON pc.photo_key = s.photo_key '
                f'WHERE {_conditions(where)}'  # nosec B608  fixed fragments and bound values
            ),
            {**where.params, 'flt_project': project_id, 'sel_import': LABEL_IMPORT_CLASS_SOURCE},
        )
    ).one()
    return SelectionAggregates(
        detections=row.detections,
        images=row.images,
        locked=row.locked,
        in_holdout=row.in_holdout,
        unlabeled=row.unlabeled,
        located=row.located,
        taken_from=row.taken_from,
        taken_to=row.taken_to,
    )


async def selection_class_counts(
    session: AsyncSession, project_id: uuid.UUID, where: FilterSql, *, top: int
) -> list[tuple[str, int]]:
    """The ``top`` largest classes of the selection as ``(class name, items)``, largest first."""
    rows = await session.execute(
        text(
            'SELECT c.name, count(*) AS n FROM item_state s '
            'JOIN project_classes c ON c.project_id = s.project_id AND c.class_id = s.class_id '
            f'WHERE {_conditions(where)} '  # nosec B608  fixed fragments and bound values
            'GROUP BY c.name ORDER BY n DESC, c.name LIMIT :sel_top'
        ),
        {**where.params, 'flt_project': project_id, 'sel_top': top},
    )
    return [(r.name, r.n) for r in rows]


async def selection_cluster_count(
    session: AsyncSession, project_id: uuid.UUID, where: FilterSql, *, partition_id: uuid.UUID
) -> int:
    """How many clusters of the serving partition ``partition_id`` the selection's items sit in."""
    row = await session.execute(
        text(
            'SELECT count(DISTINCT m.cluster_uid) FROM item_state s '
            'JOIN cluster_memberships m ON m.partition_id = :sel_partition '
            'AND m.subject_key = s.item_key '
            f'WHERE {_conditions(where)}'  # nosec B608  fixed fragments and bound values
        ),
        {**where.params, 'flt_project': project_id, 'sel_partition': partition_id},
    )
    return int(row.scalar_one())
