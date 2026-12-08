"""The selection summary: what a bulk action on a selection would touch, read from the record.

The selection is counted to its limit plus one first (15b P4); only a selection within the limit
is then aggregated, so the aggregate statements read at most ``MAX_BULK_SELECTION`` items.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.db.queries.item_filter import FilterNotMovedError
from src.db.queries.totals import count_items
from src.db.repos.selection_reads import (
    selection_aggregates,
    selection_class_counts,
    selection_cluster_count,
)
from src.db.session import project_tx
from src.schemas.curation.selection import ClassCount, SelectionSummary
from src.services.clustering.assign import serving_partition_id
from src.services.curation.item_selection import (
    MAX_BULK_SELECTION,
    ItemSelection,
    SelectionError,
    selection_where,
)


if TYPE_CHECKING:
    import datetime as dt
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

TOP_CLASSES: Final = 10
UNLABELED: Final = 'unlabeled'
OTHER: Final = 'other'
SUMMARY_COUNT_BUDGET_MS: Final = 2000


def summary_text(detections: int, images: int, locked: int) -> str:
    noun = 'detection' if detections == 1 else 'detections'
    unit = 'image' if images == 1 else 'images'
    text = f'{detections} {noun} in {images} {unit}'
    return f'{text} · {locked} locked, skipped' if locked else text


def _iso(value: dt.datetime | None) -> str | None:
    return None if value is None else value.isoformat()


async def selection_summary(
    session: AsyncSession, project_id: uuid.UUID, sel: ItemSelection
) -> SelectionSummary:
    """Counts for the selection, in one transaction.

    Raises:
        SelectionError: the selection is malformed, reads a family that has not moved, names more
            than ``MAX_BULK_SELECTION`` items, or could not be counted in time.
    """
    try:
        async with project_tx(session, project_id):
            where = await selection_where(session, project_id, sel)
            total = await count_items(
                session,
                project_id,
                where,
                cap=MAX_BULK_SELECTION,
                budget_ms=SUMMARY_COUNT_BUDGET_MS,
            )
            if total.unknown:
                msg = 'the selection could not be counted in time; narrow it'
                raise SelectionError(msg)
            if total.capped:
                msg = f'the selection names more than {MAX_BULK_SELECTION} items; the limit is {MAX_BULK_SELECTION}'
                raise SelectionError(msg)
            agg = await selection_aggregates(session, project_id, where)
            named = await selection_class_counts(session, project_id, where, top=TOP_CLASSES)
            partition = await serving_partition_id(session, project=project_id, target='item')
            clusters = (
                0
                if partition is None
                else await selection_cluster_count(
                    session, project_id, where, partition_id=partition
                )
            )
    except SelectionError:
        raise
    except (ValueError, FilterNotMovedError) as exc:
        raise SelectionError(str(exc)) from exc
    counts = [ClassCount(class_name=n, count=c) for n, c in named]
    other = agg.detections - agg.unlabeled - sum(c.count for c in counts)
    if agg.unlabeled:
        counts.append(ClassCount(class_name=UNLABELED, count=agg.unlabeled))
    if other > 0:
        counts.append(ClassCount(class_name=OTHER, count=other))
    return SelectionSummary(
        detections=agg.detections,
        images=agg.images,
        clusters=clusters,
        locked=agg.locked,
        in_holdout=agg.in_holdout,
        by_class=counts,
        taken_from=_iso(agg.taken_from),
        taken_to=_iso(agg.taken_to),
        located=agg.located,
        summary_text=summary_text(agg.detections, agg.images, agg.locked),
    )
