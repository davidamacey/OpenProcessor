"""Which crops still need the VLM: the id fetch the producer runs per project.

Read from the record (``src/db/repos/vlm_work.py``): one session per poll, item-key order, the
in-flight ids as one array. A poll continues after the last key the previous one returned (a keyset
cursor kept by the worker, :class:`SweepCursor`), so the work already done is not read again; the
project's whole range is read once per :data:`RESWEEP_AFTER_S`, to find an item that became eligible
behind the cursor (embedded later, unvalidated, an empty answer whose retry window passed).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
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
    from src.db.repos.vlm_work import PendingCrop
    from src.services.curation.vlm_scope import ScopeCache

RESWEEP_AFTER_S = 300.0
"""How long a sweep that reached the project's last item waits before it starts again from the first."""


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


@dataclass
class SweepCursor:
    """Where the next poll of one project starts: after the last item key the previous poll returned.

    A poll that returns fewer items than it asked for has reached the project's last item: ``swept_at``
    is when. Polls then read only the tail (items ingested since) until :data:`RESWEEP_AFTER_S` passed, and
    the next poll starts again from the first item. :meth:`rewind` starts over at once (a chunk that was
    released unlabelled is behind the cursor)."""

    after: int = 0
    swept_at: float | None = None

    def start(self, now: float) -> int:
        """The key the poll reads after (``0``: from the project's first item)."""
        if self.swept_at is not None and now - self.swept_at >= RESWEEP_AFTER_S:
            self.rewind()
        return self.after

    def advance(self, found: list[PendingCrop], asked: int, now: float) -> None:
        """Move past what the poll returned; note the end of the range when it returned less than ``asked``."""
        if found:
            self.after = found[-1].item_key
        if len(found) < asked:
            if self.swept_at is None:
                self.swept_at = now
        else:
            self.swept_at = None

    def rewind(self) -> None:
        self.after = 0
        self.swept_at = None


async def fetch_pending_ids(
    *,
    slug: str,
    scope_cache: ScopeCache,
    batch_size: int,
    classifier_skip_conf: float,
    cursor: SweepCursor,
    exclude_ids: list[str] | None = None,
) -> list[str]:
    """Pull up to ``batch_size`` crop IDs of the BOUND project (``slug``) that need the VLM, under
    its VLM scope policy: none when the scope is ``off`` or today's budget is spent, and at most
    what is left of the budget.

    ``cursor`` is the project's :class:`SweepCursor`; the poll reads after it and moves it. ``exclude_ids``
    (the caller's in-flight set) goes into the statement as one array: after a new sweep starts, an item
    in flight is ahead of the cursor again. A committed write is read by the next poll, so no id needs
    holding back after its chunk is released.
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
        now = time.monotonic()
        found = await pending_ids(
            session,
            project,
            after=cursor.start(now),
            limit=limit,
            busy=exclude_ids or [],
            scope=scope,
            embedded=embedded,
            classifier_sources=classifier_sources,
            skip_conf=classifier_skip_conf,
            retry_cutoff=datetime.now(UTC) - EMPTY_ANSWER_RETRY_WINDOW,
        )
        cursor.advance(found, limit, now)
        return [crop.crop_id for crop in found]
