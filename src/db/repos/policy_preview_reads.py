"""The stored items an ingest-policy preview looks at, read from the record (lane S9e-ii).

``POST /ingest/policy/preview`` replays the embedding policy over items already stored, one photo's
items at a time (the same function ingest runs). The rows come in the order that grouping needs: the
project's photos by key (``ix_photos_project_photo``), each photo's items by rank
(``ix_item_state_photo_rank``), so the read stops after ``max_items`` rows and costs the same on a
library of any size. Each item carries its embedding state in the primary item space, probed by the
vector table's and the gap list's primary keys (the rules of ``vector_state_counts``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from sqlalchemy import text

from src.db.vector_names import checked_table


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


class PreviewRow(NamedTuple):
    """One stored item as the policy sees it."""

    photo_key: int
    detector_confidence: float | None
    area: float
    class_name: str | None
    """The class the item carries now, by registry name (``None``: no class)."""
    detector_class_name: str | None
    class_source: str | None
    class_validated: bool
    holdout: bool
    embedding_state: str
    """``embedded``, ``not_selected``, ``deferred`` or ``failed``, as ``vector_state_counts`` reads it."""


_COLUMNS = (
    's.photo_key, s.detector_confidence, s.area, c.name AS class_name, s.detector_class_name, '
    's.class_source, s.class_validated, s.holdout'
)
_ORDER = (
    'FROM photos p JOIN item_state s ON s.photo_key = p.photo_key AND s.project_id = p.project_id '
    'LEFT JOIN project_classes c ON c.project_id = s.project_id AND c.class_id = s.class_id '
    'WHERE p.project_id = :project ORDER BY p.photo_key, s.rank, s.crop_id LIMIT :max_items'
)
# A scalar subquery per item, not a join: a left join of the items to the vector table is planned as a
# scan of the whole table once most items have a vector (see vector_state_counts).
_PROBES = (  # nosec B608  constant fragments; the table name is checked before it is formatted in
    ', CASE WHEN (SELECT 1 FROM {table} v WHERE v.subject_key = s.item_key) IS NOT NULL '
    "THEN 'embedded' ELSE coalesce((SELECT g.reason FROM vector_gaps g "
    'WHERE g.space_id = :space AND g.subject_key = s.item_key), '
    "'deferred') END AS embedding_state"
)
_NO_SPACE = ", 'deferred' AS embedding_state"


async def preview_rows(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    max_items: int,
    space_id: uuid.UUID | None,
    vector_table: str | None,
) -> list[PreviewRow]:
    """Up to ``max_items`` stored items of the project, grouped by photo (photos in key order, items
    in rank order), with their embedding state in the primary item space. A project with no primary
    item space (``space_id`` and ``vector_table`` ``None``) has no vectors: every item is ``deferred``.
    Call inside ``project_tx``."""
    probes = (
        _NO_SPACE if vector_table is None else _PROBES.format(table=checked_table(vector_table))
    )
    statement = f'SELECT {_COLUMNS}{probes} {_ORDER}'  # nosec B608  constant fragments and a checked table name
    params: dict[str, object] = {'project': project_id, 'max_items': max_items}
    if vector_table is not None:
        params['space'] = space_id
    rows = await session.execute(text(statement), params)
    return [PreviewRow(**{name: getattr(r, name) for name in PreviewRow._fields}) for r in rows]


__all__ = ['PreviewRow', 'preview_rows']
