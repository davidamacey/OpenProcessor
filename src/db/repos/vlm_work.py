"""What the VLM may be asked about, read from the record (15b rows 48 and 49).

Fragments over ``item_state s`` that every VLM work selector shares (the label batch, the VLM worker,
auto-label), and the statements that use them. The session is inside ``project_tx``. The lock rule is
the class half of the item lock (``selection_reads.CLASS_LOCKED``): a person's class, a validated
import's class and a holdout item are never sent to the model; a person's box does not lock the class.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import text

from src.db.queries.item_filter import FilterSql
from src.db.repos.items import item_keys_by_crop_id
from src.db.repos.selection_reads import CLASS_LOCKED, selection_crop_ids
from src.domain.ingest_class_sources import (
    LABEL_IMPORT_CLASS_SOURCE,
    OPEN_VOCAB_TARGET_CLASS_SOURCE,
    PROPAGATED_CLASS_SOURCE,
)
from src.domain.wire_ids import to_uuid, to_wire


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


def eligible_sql() -> str:
    """The items a VLM class answer may be asked for at all: not validated, not excluded, class not
    locked (the holdout is part of ``CLASS_LOCKED``). Binds ``:sel_import``."""
    return f'NOT s.class_validated AND NOT s.excluded AND NOT {CLASS_LOCKED}'


def recent_empty_sql() -> str:
    """The items whose last VLM attempt came back empty within the retry window: one row of
    ``class_opinions`` read by its primary key ``(item_key, source)``. Binds ``:retry_cutoff``."""
    return (
        'EXISTS (SELECT 1 FROM class_opinions o WHERE o.item_key = s.item_key '
        "AND o.source = 'vlm' AND o.outcome = 'empty' AND o.created_at >= :retry_cutoff)"
    )


_PENDING = (
    'SELECT s.crop_id FROM item_state s WHERE s.project_id = :p AND {eligible} AND {embedded} '
    'AND {scope} '
    'AND NOT EXISTS (SELECT 1 FROM class_opinions o WHERE o.item_key = s.item_key '
    "AND o.source = 'vlm' AND (o.outcome <> 'empty' OR o.created_at >= :retry_cutoff "
    'OR s.class_source = :open_vocab_target)) '
    'AND s.class_source IS DISTINCT FROM :propagated '
    'AND NOT coalesce(s.class_source = ANY(CAST(:classifier_sources AS text[])) '
    'AND s.class_confidence >= :skip_conf, false) '
    'AND s.crop_id <> ALL(CAST(:busy AS uuid[])) '
    'ORDER BY s.item_key LIMIT :limit'
)


async def pending_ids(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    limit: int,
    busy: Sequence[str],
    scope: FilterSql,
    embedded: FilterSql,
    classifier_sources: Sequence[str],
    skip_conf: float,
    retry_cutoff: dt.datetime,
) -> list[str]:
    """Up to ``limit`` wire ids of the items the VLM worker should be asked about, in item-key order
    (15b row 49): eligible, embedded, inside the scope, with no VLM opinion yet (an empty answer
    only keeps an item out for the retry window, an open-vocabulary target is asked once), not
    carried over by a propagation and not already settled by a confident classifier. ``busy`` is the
    caller's in-flight ids, one array; ``retry_cutoff`` is now minus the empty-answer retry window.

    Indexes: the ``item_state`` primary key in key order; ``class_opinions`` primary key
    ``(item_key, source)`` for the anti-join; the vector table's primary key (``subject_key``) for
    ``embedded``; ``cluster_memberships`` primary key ``(partition_id, subject_key)`` for the
    representatives scope.
    """
    statement = _PENDING.format(
        eligible=eligible_sql(),
        embedded=embedded.where or 'TRUE',
        scope=scope.where or 'TRUE',
    )
    rows = await session.execute(
        text(statement),  # nosec B608  fixed fragments and bound values
        {
            **embedded.params,
            **scope.params,
            'p': project_id,
            'sel_import': LABEL_IMPORT_CLASS_SOURCE,
            'retry_cutoff': retry_cutoff,
            'open_vocab_target': OPEN_VOCAB_TARGET_CLASS_SOURCE,
            'propagated': PROPAGATED_CLASS_SOURCE,
            'classifier_sources': sorted(classifier_sources),
            'skip_conf': skip_conf,
            'busy': [to_uuid(b) for b in busy],
            'limit': limit,
        },
    )
    return [to_wire(r.crop_id) for r in rows]


def sendable_where(keys: Sequence[int]) -> FilterSql:
    """The items among ``keys`` a VLM class answer may be asked for: not excluded, class not locked
    (``item_state`` primary key through ``item_key = ANY``)."""
    return FilterSql(
        f's.item_key = ANY(:sel_keys) AND NOT s.excluded AND NOT {CLASS_LOCKED}',
        {'sel_keys': sorted(keys), 'sel_import': LABEL_IMPORT_CLASS_SOURCE},
    )


async def sendable_crop_ids(
    session: AsyncSession, project_id: uuid.UUID, crop_ids: Sequence[str]
) -> list[str]:
    """The wire ids among ``crop_ids`` that may be sent to the VLM, in id order. The ids become keys
    once (``uq_items_crop_id``: ``item_state`` has no ``crop_id`` index), then the keys are filtered
    on the state row: a locked, holdout or excluded item, or one that no longer exists, is left out."""
    keys = await item_keys_by_crop_id(session, project_id, crop_ids)
    if not keys:
        return []
    return await selection_crop_ids(
        session, project_id, sendable_where(list(keys.values())), limit=len(keys)
    )


@dataclass(frozen=True)
class OracleRow:
    """An item with an import's suggested class (the oracle) and the class the VLM last matched."""

    item_key: int
    crop_id: str
    truth: str
    answer: str


async def oracle_rows(
    session: AsyncSession, project_id: uuid.UUID, *, after: int, limit: int
) -> list[OracleRow]:
    """Up to ``limit`` items past ``after`` (an ``item_key``) that hold an import's suggested class
    (the oracle name: a suggestion locks nothing, so the VLM was asked), each with the registry class
    the VLM matched (``''`` when it gave none: unmatched, new class, empty or never asked).
    ``item_state`` primary key in key order, both opinions by their primary key ``(item_key, source)``."""
    rows = await session.execute(
        text(
            'SELECT s.item_key, s.crop_id, t.class_name AS truth, o.class_name AS answer '
            'FROM item_state s JOIN class_opinions t ON t.item_key = s.item_key '
            "AND t.source = 'import_suggestion' AND t.class_name IS NOT NULL "
            'LEFT JOIN class_opinions o ON o.item_key = s.item_key '
            "AND o.source = 'vlm' AND o.outcome = 'matched' "
            'WHERE s.project_id = :p AND s.item_key > :after ORDER BY s.item_key LIMIT :limit'
        ),
        {'p': project_id, 'after': after, 'limit': limit},
    )
    return [OracleRow(r.item_key, to_wire(r.crop_id), r.truth, r.answer or '') for r in rows]
