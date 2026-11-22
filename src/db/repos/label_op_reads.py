"""What the two bulk label operations count before they write, from the record (lane S9e-ii).

*Adopt detector classes* asks which detector labels exist and how many unclassed items carry each;
*accept machine labels* asks how many items its bar matches that a protection holds back. The ids of
both selections are read by :func:`~src.db.repos.selection_reads.selection_crop_ids` over the predicates
of :mod:`src.db.queries.label_op_where`. Every function takes a session inside ``project_tx``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from sqlalchemy import text

from src.db.queries.label_op_where import PROTECTIONS, adoptable_where


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter import FilterSql

# The distinct class names of the detections of each detector analyser, one index probe per name
# (a loose index scan over ix_detections_class_name (project_id, analyser_id, class_name, item_key)):
# the cost follows the number of names, not the number of detections.
_DETECTOR_NAMES = text(
    """
    SELECT DISTINCT n.class_name FROM analysers a
    CROSS JOIN LATERAL (
        WITH RECURSIVE t(class_name, depth) AS (
            (SELECT d.class_name, 1 FROM detections d
             WHERE d.project_id = :project AND d.analyser_id = a.analyser_id
               AND d.class_name IS NOT NULL
             ORDER BY d.class_name LIMIT 1)
            UNION ALL
            SELECT (SELECT d.class_name FROM detections d
                    WHERE d.project_id = :project AND d.analyser_id = a.analyser_id
                      AND d.class_name > t.class_name
                    ORDER BY d.class_name LIMIT 1), t.depth + 1
            FROM t WHERE t.class_name IS NOT NULL AND t.depth < :lop_limit
        )
        SELECT class_name FROM t WHERE class_name IS NOT NULL
    ) n
    WHERE a.kind = 'detector'
    ORDER BY n.class_name LIMIT :lop_limit
    """
)


async def detector_names(session: AsyncSession, project_id: uuid.UUID, *, limit: int) -> list[str]:
    """Up to ``limit`` distinct class names the project's detector analysers gave, in name order."""
    rows = await session.execute(_DETECTOR_NAMES, {'project': project_id, 'lop_limit': limit})
    return [r.class_name for r in rows]


async def adoptable_by_name(
    session: AsyncSession, project_id: uuid.UUID, *, limit: int
) -> dict[str, int]:
    """Adoptable items per detector label (the predicate of :func:`adoptable_where`), the ``limit``
    busiest labels."""
    where = adoptable_where()
    rows = await session.execute(
        text(
            'SELECT s.detector_class_name AS name, count(*) AS n FROM item_state s '
            f'WHERE s.project_id = :flt_project AND {where.where} '  # nosec B608  fixed fragments and bound values
            'GROUP BY 1 ORDER BY n DESC, 1 LIMIT :lop_limit'
        ),
        {**where.params, 'flt_project': project_id, 'lop_limit': limit},
    )
    return {r.name: r.n for r in rows}


class HeldBackCounts(NamedTuple):
    """Items the bar matches that the accept will not write, by the first protection that applies."""

    excluded: int
    holdout: int
    audit_sample: int
    locked: int


def _held_back_sql() -> str:
    """One ``count(*) FILTER`` per protection, each excluding the protections reported before it so
    no item is counted twice."""
    columns: list[str] = []
    earlier: list[str] = []
    for name, protection in PROTECTIONS:
        condition = ' AND '.join([*(f'NOT {e}' for e in earlier), protection])
        columns.append(f'count(*) FILTER (WHERE {condition}) AS {name}')
        earlier.append(protection)
    anyone = ' OR '.join(protection for _name, protection in PROTECTIONS)
    return (
        f'SELECT {", ".join(columns)} FROM item_state s '  # nosec B608  constant fragments
        f'WHERE s.project_id = :flt_project AND ({{where}}) AND ({anyone})'
    )


async def accept_held_back(
    session: AsyncSession, project_id: uuid.UUID, where: FilterSql
) -> HeldBackCounts:
    """The items ``where`` (the bar, and the caller's filter) selects that a protection holds back,
    in one statement."""
    statement = _held_back_sql().format(where=where.where)  # nosec B608  fixed fragments
    row = (
        await session.execute(text(statement), {**where.params, 'flt_project': project_id})
    ).one()
    return HeldBackCounts(*row)


__all__ = [
    'HeldBackCounts',
    'accept_held_back',
    'adoptable_by_name',
    'detector_names',
]
