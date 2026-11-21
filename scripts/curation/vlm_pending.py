"""Which crops still need the VLM: the id fetch the producer runs per project.

Read from the record (``src/db/repos/vlm_work.py``): one session per poll, item-key order, the
in-flight ids as one array.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

from src.config.project_context import current_project_id
from src.db.queries.item_filter import item_filter_sql
from src.db.repos.item_reads import resolve_scope
from src.db.repos.vlm_work import pending_ids
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_state import EMBEDDED
from src.domain.ingest_class_sources import classifier_class_sources
from src.domain.item_filter import ItemFilter
from src.services.curation.vlm_class_attempt import EMPTY_ANSWER_RETRY_WINDOW
from src.services.curation.vlm_scope import budget_left, scope_filter


if TYPE_CHECKING:
    from src.services.curation.vlm_scope import ScopeCache


_classifier_sources_empty_warned = False
_EMBEDDED = ItemFilter(embedding_state=[EMBEDDED])


def _warn_classifier_sources_empty_once() -> None:
    """Log once (not every poll) that the 'classifier already confident'
    guard is inactive because classifier_class_sources() is
    empty in this environment."""
    global _classifier_sources_empty_warned  # noqa: PLW0603 - warn-once flag
    if not _classifier_sources_empty_warned:
        _classifier_sources_empty_warned = True
        print(
            '[vlm-worker] classifier_class_sources() is empty; the '
            "'classifier already confident' skip guard is inactive -- "
            'every crop is a VLM candidate regardless of classifier confidence.'
        )


async def fetch_pending_ids(
    *,
    slug: str,
    scope_cache: ScopeCache,
    batch_size: int,
    classifier_skip_conf: float,
    exclude_ids: list[str] | None = None,
) -> list[str]:
    """Pull up to ``batch_size`` crop IDs of the BOUND project (``slug``) that need the VLM, under
    its VLM scope policy: none when the scope is ``off`` or today's budget is spent, and at most
    what is left of the budget.

    ``exclude_ids`` (the caller's in-flight set) goes into the statement as one array. A committed
    write is read by the next poll, so no id needs holding back after its chunk is released.
    """
    project = current_project_id()
    classifier_sources = sorted(classifier_class_sources())
    if not classifier_sources:
        _warn_classifier_sources_empty_once()
    async with async_session_factory()() as session, project_tx(session, project):
        policy, reps, part = await scope_cache.get(session, project, slug)
        scope = scope_filter(policy, reps=reps, part=part)
        remaining = await budget_left(session, project, policy)
        limit = batch_size if remaining is None else min(batch_size, remaining)
        if scope is None or limit <= 0:
            return []
        embedded = item_filter_sql(_EMBEDDED, await resolve_scope(session, project, _EMBEDDED))
        return await pending_ids(
            session,
            project,
            limit=limit,
            busy=exclude_ids or [],
            scope=scope,
            embedded=embedded,
            classifier_sources=classifier_sources,
            skip_conf=classifier_skip_conf,
            retry_cutoff=datetime.now(UTC) - EMPTY_ANSWER_RETRY_WINDOW,
        )
