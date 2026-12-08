"""Which items the auto-label VLM stage sends to the VLM, read from the record.

Two scopes:

* **Global sweep** (default): every eligible item except those the VLM need not see: classifier-labeled
  at or above the skip confidence, ``vlm_unmatched`` (it already failed once), items the region worker's
  combined call classified in the last 24 h, and items whose last VLM class attempt in the retry window
  came back empty. Optionally narrowed to one ``class_id``. The run's scope is the ``vlm_scope`` it was
  started with, else the whole project: the project policy's stored scope belongs to the background
  worker (:mod:`~src.services.curation.vlm_policy`), and an Auto-label a person starts is never empty
  because of it. The policy's budget and sample still apply.
* **Cluster scope** (``cluster_uid`` set on ``POST /pipeline/auto_label[/start]``): an operator
  explicitly asked for this cluster, so every eligible member is labeled. The scope policy does not
  apply to an explicit request.

Eligible is :func:`~src.db.repos.vlm_work.eligible_sql`: not validated, not excluded, class not locked
(a person's, a validated import's, the frozen holdout). A machine run never selects what it may not
write, so a person's decision cannot be undone by it. The statements are in ``vlm_work``; this module
builds their ``WHERE`` from the run's options and walks the answer in item-key order.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from src.config.project_context import current_project_id
from src.db.queries.item_filter import FilterSql, item_filter_sql
from src.db.repos import vlm_work
from src.db.repos.item_reads import resolve_scope
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_state import EMBEDDED
from src.domain.ingest_class_sources import classifier_class_sources
from src.domain.item_filter import ItemFilter
from src.services.curation.vlm_class_attempt import EMPTY_ANSWER_RETRY_WINDOW
from src.services.curation.vlm_policy_store import get_vlm_policy
from src.services.curation.vlm_scope import budget_left, scope_filter, served_representatives


if TYPE_CHECKING:
    import uuid
    from collections.abc import Awaitable, Callable

    from sqlalchemy.ext.asyncio import AsyncSession

_NOTHING = FilterSql('FALSE', {})
COMBINED_RECENT_WINDOW = timedelta(hours=24)
"""An item the region worker's combined call classified within this window is not asked again."""


async def _read[T](call: Callable[[AsyncSession, uuid.UUID], Awaitable[T]]) -> T:
    """``call`` in one short session of the bound project."""
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        return await call(session, project)


@dataclass(frozen=True)
class VlmSelection:
    where: FilterSql | None
    """The items to label (``None``: the policy or the budget lets none through); the page and the
    count statements add the eligibility rule."""
    scope: FilterSql
    """The run's scope alone (class, cluster, item filter), for the "left for a person" count."""
    embedded_scope: FilterSql
    """The scope restricted to the items that have a vector, for the reason of an empty run."""
    cap: int | None
    """Most crops this run may label; ``None`` = no limit."""
    empty_reason: str | None = None
    """Why nothing can be selected, when the policy (not the data) is the cause."""


async def _scope_sql(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    class_id: int | None,
    cluster_uid: uuid.UUID | None,
    item_filter: ItemFilter | None,
) -> tuple[FilterSql, FilterSql]:
    """``(scope, embedded scope)``: the item filter with the run's class and cluster, the second also
    asking for a vector (only embedded items reach the VLM, as in the worker). A filter that asks for
    states without ``embedded`` leaves nothing for the second."""
    base = item_filter or ItemFilter()
    update: dict[str, object] = {}
    if class_id is not None:
        update['class_id'] = class_id
    if cluster_uid is not None:
        update['cluster_uids'] = [cluster_uid]
    base = base.model_copy(update=update)
    probe = base.model_copy(update={'embedding_state': [EMBEDDED]})
    filter_scope = await resolve_scope(session, project, probe)
    scope = item_filter_sql(base, filter_scope)
    if base.embedding_state and EMBEDDED not in base.embedding_state:
        return scope, _NOTHING
    return scope, item_filter_sql(probe, filter_scope)


def run_scope(scope_override: str | None) -> str:
    """The scope of a sweep run: the one it was started with, else the whole project."""
    return 'all' if scope_override is None else scope_override


async def resolve_vlm_selection(
    *,
    class_id: int | None,
    cluster_uid: uuid.UUID | None,
    classifier_confidence_skip_vlm: float,
    item_filter: ItemFilter | None,
    max_vlm_crops: int,
    scope_override: str | None,
    now: datetime | None = None,
) -> VlmSelection:
    """The sweep's ``WHERE`` and crop cap under the bound project's VLM policy.

    ``scope_override`` (the ``vlm_scope`` request parameter) replaces the stored scope for this run.
    The cap is the smaller of ``max_vlm_crops`` (0 = all) and what is left of the policy's daily
    budget; an exhausted budget selects nothing. A ``cluster_uid`` run is an explicit request: no
    policy, no budget.
    """
    cap = max_vlm_crops if max_vlm_crops > 0 else None
    policy = None if cluster_uid is not None else await get_vlm_policy()
    if policy is not None:
        policy = policy.model_copy(update={'scope': run_scope(scope_override)})
    moment = now or datetime.now(UTC)

    async def read(session: AsyncSession, project: uuid.UUID) -> VlmSelection:
        scope, embedded = await _scope_sql(
            session, project, class_id=class_id, cluster_uid=cluster_uid, item_filter=item_filter
        )
        if policy is None:
            return VlmSelection(embedded, scope, embedded, cap)
        reps, part = (
            await served_representatives(session, project, per_cluster=policy.per_cluster)
            if policy.scope == 'representatives'
            else (None, None)
        )
        scope_policy = scope_filter(policy, reps=reps, part=part)
        if scope_policy is None:
            return VlmSelection(None, scope, embedded, cap, "this run's VLM scope is 'off'")
        remaining = await budget_left(session, project, policy)
        if remaining == 0:
            spent = f"today's VLM budget ({policy.max_crops_per_day} crops) is spent"
            return VlmSelection(None, scope, embedded, 0, spent)
        sweep = vlm_work.sweep_sql(
            classifier_sources=sorted(classifier_class_sources()),
            skip_conf=classifier_confidence_skip_vlm,
            combined_cutoff=moment - COMBINED_RECENT_WINDOW,
            retry_cutoff=moment - EMPTY_ANSWER_RETRY_WINDOW,
        )
        where = vlm_work.all_of(embedded, sweep, scope_policy)
        capped = cap if remaining is None else (remaining if cap is None else min(cap, remaining))
        return VlmSelection(where, scope, embedded, capped)

    return await _read(read)


@dataclass(frozen=True)
class VlmPlan:
    """What an auto-label run would send to the VLM, asked before it starts."""

    scope: str | None
    """The sweep's scope (``None`` for a cluster run, which labels every member)."""
    selected: int
    """Items the run would label, after its ``max_vlm_crops`` and the day's budget."""
    cap: int | None
    empty_reason: str | None
    """Why ``selected`` is 0; ``None`` when it is not."""


async def plan_vlm_stage(
    *,
    class_id: int | None,
    cluster_uid: uuid.UUID | None,
    classifier_confidence_skip_vlm: float,
    item_filter: ItemFilter | None,
    max_vlm_crops: int,
    scope_override: str | None,
) -> VlmPlan:
    """The count a person sees before starting a run: the same selection and cap the run takes,
    counted once. An empty answer says why."""
    selection = await resolve_vlm_selection(
        class_id=class_id,
        cluster_uid=cluster_uid,
        classifier_confidence_skip_vlm=classifier_confidence_skip_vlm,
        item_filter=item_filter,
        max_vlm_crops=max_vlm_crops,
        scope_override=scope_override,
    )
    selected = await planned_count(selection)
    reason = None
    if not selected:
        reason = selection.empty_reason or await explain_empty_vlm_selection(selection)
    return VlmPlan(
        scope=None if cluster_uid is not None else run_scope(scope_override),
        selected=selected,
        cap=selection.cap,
        empty_reason=reason,
    )


async def planned_count(selection: VlmSelection) -> int:
    """How many items the run will label: the count of its selection, within its cap."""
    if selection.where is None:
        return 0
    selected = await count_selected(selection)
    return selected if selection.cap is None else min(selected, selection.cap)


async def count_selected(selection: VlmSelection) -> int:
    """How many items the run will label before its cap: one exact count for sizing (the progress
    total), taken once at the start."""
    where = selection.where
    if where is None:
        return 0
    return await _read(
        lambda session, project: vlm_work.autolabel_count(session, project, where=where)
    )


@dataclass
class SelectionCursor:
    """The selection walked in ``item_key`` order, a page per ``take``.

    The key is the primary key of ``item_state``: the run's own writes (a class, an opinion, an
    ``updated_at``) never move an item past or behind it, so each selected item is met once. The
    workers of one run share the cursor; ``take`` is serialised so two of them never read the same
    page.
    """

    where: FilterSql
    cap: int | None
    after: int = 0
    taken: int = 0
    _turn: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)

    async def take(self, n: int) -> list[str]:
        """Up to ``n`` wire crop ids past the last one taken, fewer at the cap or the end."""
        async with self._turn:
            limit = n if self.cap is None else min(n, self.cap - self.taken)
            if limit <= 0:
                return []
            where, after = self.where, self.after
            page = await _read(
                lambda session, project: vlm_work.autolabel_page(
                    session, project, where=where, after_key=after, limit=limit
                )
            )
            if page:
                self.after = page[-1][0]
                self.taken += len(page)
            return [crop_id for _, crop_id in page]


VLM_OFF_REASON = 'run_vlm=false (the default); pass run_vlm=true to run the VLM stage'


def skipped_vlm_stage(reason: str = VLM_OFF_REASON) -> dict[str, object]:
    return {'skipped': True, 'reason': reason, 'predicted': 0, 'updated': 0}


async def count_unvalidated_remaining(scope: FilterSql) -> int:
    """Items in ``scope`` a person has not validated yet: the dashboard's "left for a person"."""
    return await _read(
        lambda session, project: vlm_work.autolabel_count(
            session, project, where=scope, eligible=False
        )
    )


async def scope_of(
    *,
    class_id: int | None,
    cluster_uid: uuid.UUID | None,
    item_filter: ItemFilter | None,
) -> FilterSql:
    """The run's scope alone, for a run with no VLM stage."""

    async def read(session: AsyncSession, project: uuid.UUID) -> FilterSql:
        scope, _ = await _scope_sql(
            session, project, class_id=class_id, cluster_uid=cluster_uid, item_filter=item_filter
        )
        return scope

    return await _read(read)


async def explain_empty_vlm_selection(selection: VlmSelection) -> str:
    """Why the VLM stage selected nothing, so an empty run is never a silent ``0/0``: no items in
    scope, none embedded yet (the VLM only sees embedded items), or every unvalidated one excluded by
    the sweep rules. The counts use the same fragments as the selection."""
    unvalidated = await count_unvalidated_remaining(selection.scope)
    if unvalidated == 0:
        return 'no unvalidated items in scope'
    embedded = await count_unvalidated_remaining(selection.embedded_scope)
    if embedded == 0:
        return (
            f'{unvalidated} unvalidated item(s) in scope but none embedded yet; the VLM '
            'only labels embedded items (pass embed_missing=true or wait for the embedder)'
        )
    return (
        f'all {embedded} embedded unvalidated item(s) were excluded from the sweep '
        '(classifier-labeled at/above classifier_confidence_skip_vlm, vlm_unmatched, '
        'verified by the region worker in the last 24 h, or an empty VLM answer in the '
        'retry window); use cluster_uid scope to force a cluster'
    )


__all__ = [
    'COMBINED_RECENT_WINDOW',
    'SelectionCursor',
    'VlmPlan',
    'VlmSelection',
    'count_selected',
    'count_unvalidated_remaining',
    'explain_empty_vlm_selection',
    'plan_vlm_stage',
    'planned_count',
    'resolve_vlm_selection',
    'run_scope',
    'scope_of',
    'skipped_vlm_stage',
]
