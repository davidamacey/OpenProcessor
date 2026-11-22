"""Accept machine labels: a person validates the machine's class on many items at once.

The detector's and the VLM's labels sit in "Check machine labels" until someone confirms them one
by one. This counts what a bar (``min_confidence``, ``sources``, an item filter) would accept, by
class and with what is held back and why, and queues the recorded label operation that does it
(kind ``accept_machine``, undone like any label operation). The per-item merge and the rule of
which labels qualify are in :mod:`~src.services.curation.label_ops.accept_merge`.

Never written: an item a person or an import validated, one in the test holdout, an excluded or
review-dismissed one, one drawn into an open accuracy audit, and one whose class is deprecated or
the region class.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.core.logging import get_logger
from src.db.queries.item_filter import (
    FilterNotMovedError,
    FilterSql,
    item_filter_sql,
    refuse_pending,
)
from src.db.queries.label_op_where import accept_bar, accept_where, all_of, in_classes
from src.db.repos.item_reads import resolve_scope
from src.db.repos.label_op_reads import accept_held_back
from src.db.repos.selection_reads import selection_class_counts, selection_crop_ids
from src.db.session import project_tx
from src.domain.ingest_class_sources import HUMAN_BULK_ACCEPT_LABEL_SOURCE
from src.services.curation.item_selection import MAX_BULK_SELECTION, SelectionError
from src.services.curation.label_ops import record as label_op_record
from src.services.curation.label_ops.accept_merge import ACCEPT_WRITER, accept_class_sources
from src.services.curation.label_ops.store import NewLabelOp
from src.services.curation.region_class import item_classes
from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection, Iterable

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.clients.curation_opensearch import RegistryClassEntry
    from src.domain.item_filter import ItemFilter

logger = get_logger(__name__)

MAX_CLASSES = 5000
"""Distinct classes one count reads."""


@dataclass(frozen=True)
class HeldBack:
    """Items the bar matches that the operation will not write, by the first reason that applies
    (excluded or dismissed, then holdout, open audit sample, validated, deprecated class)."""

    excluded: int
    holdout: int
    audit_sample: int
    locked: int
    deprecated_class: int


@dataclass(frozen=True)
class AcceptPlan:
    """What accepting would do."""

    by_class: tuple[tuple[str, int], ...]
    """``(class_name, items)`` per active class, most items first."""
    held_back: HeldBack
    classes: dict[str, tuple[int, str]]
    """The active registry classes the items carry, by name (registry-name form), to
    ``(class_id, class_name)``: the only classes the merge may write."""
    where: FilterSql
    """The items the operation writes, before the cap (over ``item_state s``)."""

    @property
    def items(self) -> int:
        return sum(n for _, n in self.by_class)


def active_classes(classes: Iterable[RegistryClassEntry]) -> dict[str, tuple[int, str]]:
    """The classes a whole item may be given: active, and not the region class."""
    return {
        normalize_class_name(c.class_name): (c.class_id, c.class_name)
        for c in item_classes(classes)
    }


async def _filter_where(
    session: AsyncSession, project_id: uuid.UUID, item_filter: ItemFilter | None
) -> FilterSql:
    """The caller's filter as SQL (call inside ``project_tx``); no filter constrains nothing. The
    protections are not applied here: those are counted apart.

    Raises:
        SelectionError: a malformed band or id, or a filter field whose family has not moved.
    """
    if item_filter is None:
        return FilterSql('', {})
    try:
        refuse_pending(item_filter)
        return item_filter_sql(item_filter, await resolve_scope(session, project_id, item_filter))
    except (FilterNotMovedError, ValueError) as exc:
        raise SelectionError(str(exc)) from exc


async def plan_accept(
    session: AsyncSession,
    project_id: uuid.UUID,
    classes: Iterable[RegistryClassEntry],
    *,
    min_confidence: float,
    sources: Collection[str],
    item_filter: ItemFilter | None,
) -> AcceptPlan:
    """Count what the bar would accept and what it holds back, by class (one read) and by
    protection (one read).

    Raises:
        SelectionError: the filter is malformed (a 422 for the caller).
    """
    active = active_classes(classes)
    class_sources = accept_class_sources(sources)
    async with project_tx(session, project_id):
        flt = await _filter_where(session, project_id, item_filter)
        writable = all_of(accept_where(min_confidence, class_sources), flt)
        counts = dict(await selection_class_counts(session, project_id, writable, top=MAX_CLASSES))
        held = await accept_held_back(
            session, project_id, all_of(accept_bar(min_confidence, class_sources), flt)
        )
    if len(counts) >= MAX_CLASSES:
        logger.warning('accept_machine_truncated', classes=MAX_CLASSES)
    named = {key: active[key] for name in counts if (key := normalize_class_name(name)) in active}
    by_class = sorted(
        (
            (named[key][1], n)
            for name, n in counts.items()
            if (key := normalize_class_name(name)) in named
        ),
        key=lambda kv: (-kv[1], kv[0]),
    )
    held_back = HeldBack(
        excluded=held.excluded,
        holdout=held.holdout,
        audit_sample=held.audit_sample,
        locked=held.locked,
        deprecated_class=sum(
            n for name, n in counts.items() if normalize_class_name(name) not in active
        ),
    )
    where = all_of(writable, in_classes([class_id for class_id, _name in named.values()]))
    return AcceptPlan(tuple(by_class), held_back, named, where)


@dataclass(frozen=True)
class AcceptStart:
    """What :func:`start_accept` did."""

    plan: AcceptPlan
    op_id: uuid.UUID | None
    job_id: uuid.UUID | None
    """The recorded operation and its job; ``None`` when nothing qualified."""
    remaining: int
    """Items beyond this operation (it writes at most ``MAX_BULK_SELECTION``): accept again."""


async def start_accept(
    session: AsyncSession,
    project: uuid.UUID,
    classes: Iterable[RegistryClassEntry],
    *,
    min_confidence: float,
    sources: Collection[str],
    item_filter: ItemFilter | None,
) -> AcceptStart:
    """Queue the recorded operation that accepts the labels :func:`plan_accept` counted."""
    plan = await plan_accept(
        session,
        project,
        classes,
        min_confidence=min_confidence,
        sources=sources,
        item_filter=item_filter,
    )
    ids: list[str] = []
    if plan.items:
        async with project_tx(session, project):
            ids = await selection_crop_ids(session, project, plan.where, limit=MAX_BULK_SELECTION)
    if not ids:
        return AcceptStart(plan, None, None, 0)
    op_id, job = await label_op_record.start(
        session,
        project,
        op=NewLabelOp(
            kind='accept_machine',
            writer=ACCEPT_WRITER,
            class_name=None,
            class_id=None,
            label_source=HUMAN_BULK_ACCEPT_LABEL_SOURCE,
            target='selection',
            selected=len(ids),
        ),
        spec={
            'kind': 'accept_machine',
            'writer': ACCEPT_WRITER,
            'min_confidence': min_confidence,
            'sources': sorted(sources),
            'classes': {name: list(v) for name, v in plan.classes.items()},
        },
        ids=ids,
    )
    return AcceptStart(plan, op_id, job.id, max(0, plan.items - len(ids)))


__all__ = [
    'MAX_CLASSES',
    'AcceptPlan',
    'AcceptStart',
    'HeldBack',
    'active_classes',
    'plan_accept',
    'start_accept',
]
