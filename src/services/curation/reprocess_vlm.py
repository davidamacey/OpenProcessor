"""The ``vlm`` scope: clear a VLM class answer so the VLM worker and auto-label select the item again.

On the record the VLM's answer is a ``class_opinions`` row (source ``vlm``); the item's class is the
fold of its opinions and a person's claims. Deleting the opinion of an item whose class a VLM reply
decided gives it the class it had without it (the detector's, an import's suggestion, ...) and the
VLM stage sees it unanswered. A class a person decided (a claim) or the hold-out locks is never
touched: the predicate is :data:`~src.db.queries.rerun_locks.CLASS_LOCKED`, and the opinion of an
item whose class is not a VLM's is left alone.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.project_context import current_project_id
from src.db.queries.item_filter import FilterSql
from src.db.repos.items import lock_items
from src.db.repos.rerun_reads import vlm_counts, vlm_eligible_page
from src.db.repos.rerun_writes import delete_vlm_opinions
from src.db.session import async_session_factory, project_tx
from src.services.curation.class_sources import VLM_CLASS_SOURCES
from src.services.curation.reprocess_models import ReprocessScopeResult
from src.services.record.apply import apply
from src.services.record.context import fold_context


if TYPE_CHECKING:
    from collections.abc import Sequence

PAGE = 500
_SOURCES = sorted(VLM_CLASS_SOURCES)


def keys_where(item_keys: Sequence[int]) -> FilterSql:
    """The explicit items as a selection over ``item_state s``."""
    return FilterSql('s.item_key = ANY(CAST(:vlm_keys AS bigint[]))', {'vlm_keys': list(item_keys)})


async def plan_vlm(where: FilterSql, *, not_found: int = 0) -> ReprocessScopeResult:
    """The dry run: selected, class-locked and eligible items, in one statement."""
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        total, locked, eligible = await vlm_counts(session, project, where, _SOURCES)
    return ReprocessScopeResult(
        scope='vlm',
        selected=total,
        locked_skipped=locked,
        not_found=not_found,
        detail={'eligible': eligible},
    )


async def apply_vlm(where: FilterSql) -> int:
    """Clear the VLM answer of every eligible item ``where`` selects, a keyset page of
    :data:`PAGE` items in a transaction each (the items locked first, the eligibility read again
    under the lock); returns how many were rewritten."""
    project = current_project_id()
    done = 0
    after = 0
    while True:
        async with async_session_factory()() as session, project_tx(session, project):
            keys = await vlm_eligible_page(
                session, project, where, _SOURCES, after=after, limit=PAGE
            )
            if not keys:
                return done
            held = await lock_items(session, keys)
            again = keys_where(held)
            now = await vlm_eligible_page(
                session, project, again, _SOURCES, after=0, limit=len(held)
            )
            if now:
                await delete_vlm_opinions(session, now)
                await apply(
                    session, project, item_keys=now, context=await fold_context(session, project)
                )
            done += len(now)
        after = keys[-1]
        if len(keys) < PAGE:
            return done


__all__ = ['apply_vlm', 'keys_where', 'plan_vlm']
