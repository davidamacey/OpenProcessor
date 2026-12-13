"""What the VLM may be asked about, read from the record (15b rows 48 and 49).

Fragments over ``item_state s`` that every VLM work selector shares (the label batch, the VLM worker,
auto-label), and the statements that use them. The session is inside ``project_tx``. The lock rule is
the class half of the item lock (``selection_reads.CLASS_LOCKED``): a person's class, a validated
import's class and a holdout item are never sent to the model; a person's box does not lock the class.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

from sqlalchemy import func, text

from src.db.queries.item_filter import FilterSql
from src.db.repos.items import item_keys_by_crop_id
from src.db.repos.selection_reads import CLASS_LOCKED, selection_crop_ids
from src.domain.fold_class import VLM_UNMATCHED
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
    'SELECT s.item_key, s.crop_id FROM item_state s WHERE s.project_id = :p AND s.item_key > :after '
    'AND {eligible} AND {embedded} AND {scope} '
    'AND NOT EXISTS (SELECT 1 FROM class_opinions o WHERE o.item_key = s.item_key '
    "AND o.source = 'vlm' AND (o.outcome <> 'empty' OR o.created_at >= :retry_cutoff "
    'OR s.class_source = :open_vocab_target)) '
    'AND s.class_source IS DISTINCT FROM :propagated '
    'AND NOT coalesce(s.class_source = ANY(CAST(:classifier_sources AS text[])) '
    'AND s.class_confidence >= :skip_conf, false) '
    'AND s.crop_id <> ALL(CAST(:busy AS uuid[])) '
    'ORDER BY s.item_key LIMIT :limit'
)


class PendingCrop(NamedTuple):
    """One item the worker should ask about: its key (the cursor the next read starts after) and wire id."""

    item_key: int
    crop_id: str


async def pending_ids(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    after: int,
    limit: int,
    busy: Sequence[str],
    scope: FilterSql,
    embedded: FilterSql,
    classifier_sources: Sequence[str],
    skip_conf: float,
    retry_cutoff: dt.datetime,
) -> list[PendingCrop]:
    """Up to ``limit`` items the VLM worker should be asked about, in item-key order after the key
    ``after`` (a keyset cursor: ``0`` starts at the project's first item; 15b row 49): eligible, embedded, inside the scope, with no VLM opinion yet (an empty answer
    only keeps an item out for the retry window, an open-vocabulary target is asked once), not
    carried over by a propagation and not already settled by a confident classifier. ``busy`` is the
    caller's in-flight ids, one array; ``retry_cutoff`` is now minus the empty-answer retry window.

    Indexes: ``ix_item_state_project_key`` (``project_id``, ``item_key``) for the keyset range of the
    project: the primary key would walk every project's keys; ``class_opinions`` primary key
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
            'after': after,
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
    return [PendingCrop(int(r.item_key), to_wire(r.crop_id)) for r in rows]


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


def all_of(*parts: FilterSql) -> FilterSql:
    """The fragments joined with AND (each in parentheses, an empty one left out), their bound values
    merged: the names of one statement's fragments never collide (``flt`` from the item filter,
    ``al_`` from :func:`sweep_sql`, the scope policy's own)."""
    wheres = [f'({p.where})' for p in parts if p.where]
    return FilterSql(' AND '.join(wheres), {k: v for p in parts for k, v in p.params.items()})


def sweep_sql(
    *,
    classifier_sources: Sequence[str],
    skip_conf: float,
    combined_cutoff: dt.datetime,
    retry_cutoff: dt.datetime,
) -> FilterSql:
    """What the auto-label sweep leaves out of the eligible items: an item a classifier already
    settled at ``skip_conf`` or above, a class the VLM could not match or a propagation carried, an
    item the region worker's combined call classified since ``combined_cutoff`` and one whose last
    VLM attempt came back empty since ``retry_cutoff``. Both opinion probes read the primary key
    ``(item_key, source)`` of ``class_opinions``; the combined-call one is a correlated scalar
    subquery, which the planner cannot turn into one scan of every combined opinion."""
    where = (
        'NOT coalesce(s.class_source = ANY(CAST(:al_classifier_sources AS text[])) '  # nosec B608  fixed fragments
        'AND s.class_confidence >= :al_skip_conf, false) '
        'AND s.class_source IS DISTINCT FROM :al_unmatched '
        'AND s.class_source IS DISTINCT FROM :al_propagated '
        'AND NOT coalesce((SELECT true FROM class_opinions c WHERE c.item_key = s.item_key '
        "AND c.source = 'vlm' AND c.via = 'combined' AND c.created_at >= :al_combined_cutoff), false) "
        f'AND NOT {recent_empty_sql()}'
    )
    return FilterSql(
        where,
        {
            'al_classifier_sources': sorted(classifier_sources),
            'al_skip_conf': skip_conf,
            'al_unmatched': VLM_UNMATCHED,
            'al_propagated': PROPAGATED_CLASS_SOURCE,
            'al_combined_cutoff': combined_cutoff,
            'retry_cutoff': retry_cutoff,
        },
    )


def _autolabel_conditions(where: FilterSql, *, eligible: bool) -> str:
    base = eligible_sql() if eligible else 'NOT s.class_validated'
    return ' AND '.join(c for c in ('s.project_id = :flt_project', base, where.where) if c)


def _autolabel_params(project_id: uuid.UUID, where: FilterSql) -> dict[str, object]:
    return {**where.params, 'flt_project': project_id, 'sel_import': LABEL_IMPORT_CLASS_SOURCE}


async def autolabel_page(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    where: FilterSql,
    after_key: int,
    limit: int,
) -> list[tuple[int, str]]:
    """Up to ``limit`` ``(item_key, wire crop id)`` of the eligible items ``where`` selects with an
    ``item_key`` above ``after_key``, in key order (15b row 50). The cursor is the key, which no
    write of the run moves: an item the run labelled in one page is not met again in the next, as it
    would be on ``updated_at``. The ``item_state`` primary key in key order; ``where`` carries the
    filter, the embedded state, the sweep rules and the scope (see :func:`sweep_sql`)."""
    statement = (
        'SELECT s.item_key, s.crop_id FROM item_state s '  # nosec B608  fixed fragments and bound values
        f'WHERE {_autolabel_conditions(where, eligible=True)} AND s.item_key > :al_after '
        'ORDER BY s.item_key LIMIT :al_limit'
    )
    rows = await session.execute(
        text(statement),
        {**_autolabel_params(project_id, where), 'al_after': after_key, 'al_limit': limit},
    )
    return [(r.item_key, to_wire(r.crop_id)) for r in rows]


async def autolabel_count(
    session: AsyncSession, project_id: uuid.UUID, *, where: FilterSql, eligible: bool = True
) -> int:
    """The exact number of items ``where`` selects: the eligible ones (the run's size), or with
    ``eligible=False`` every one not yet validated (the dashboard's "left for a person"). One
    statement over the same fragments as :func:`autolabel_page`."""
    statement = (
        'SELECT count(*) FROM item_state s '  # nosec B608  fixed fragments and bound values
        f'WHERE {_autolabel_conditions(where, eligible=eligible)}'
    )
    return int(
        (await session.execute(text(statement), _autolabel_params(project_id, where))).scalar_one()
    )


def database_clock() -> Any:
    """The database clock as a column value of an insert or an update."""
    return func.now()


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
