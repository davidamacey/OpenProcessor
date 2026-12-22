"""The start of the region stage for the items a copy brought into a project.

The region worker polls ``item_region_results`` for a pending status, and ingest writes it for the
items it creates (:mod:`src.services.curation.ingest_region_seed`). A copied item with no region
result and no person's box has no status, so nothing would ever reach it: with a region profile
active in the target, those in the profile's scope are queued here, in the page's transaction.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.region_state import NO_PROFILE_ANALYSER
from src.db.params import chunked
from src.db.repos.analysers import get_or_create_analyser
from src.db.repos.rerun_writes import reset_region_results
from src.services.config_store import get_config_store
from src.services.curation.item_doc import region_seed_status
from src.services.curation.region_scope import active_parent_classes, in_parent_classes
from src.services.record.apply import apply
from src.services.record.human import CHUNK, see_items


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.projects.combine.source import SourceItem
    from src.services.record.apply import FoldContext


async def region_parents() -> tuple[str, ...] | None:
    """The parent classes of the BOUND project's active region profile (empty: every item), or
    ``None`` with no active profile: nothing is queued."""
    await get_config_store().ensure_fresh()
    if region_seed_status() is None:
        return None
    return tuple(active_parent_classes())


def _proposal(item: SourceItem) -> str | None:
    """The detector's own class of the item, as the worker reads it (the first named detection)."""
    rows = sorted(item.results.get('detections', ()), key=lambda r: r['detection_key'])
    return next((r['proposal_name'] for r in rows if r.get('proposal_name')), None)


async def seed_copied(
    session: AsyncSession,
    project: uuid.UUID,
    items: Mapping[int, SourceItem],
    *,
    parents: tuple[str, ...] | None,
    context: FoldContext,
) -> None:
    """Queue the copied ``items`` (by their item key in ``project``) that are in the scope
    ``parents`` and whose fold has no region status: a region result or a person's box or verdict
    gives one, and such an item is left as it is."""
    if parents is None or not items:
        return
    analyser: int | None = None
    for chunk in chunked(sorted(items), 1, cap=CHUNK):
        seen = await see_items(session, project, chunk, context=context)
        wanted = [
            key
            for key, one in seen.items()
            if one.state.region_status is None
            and in_parent_classes(
                parents, class_name=one.state.class_name, proposal_name=_proposal(items[key])
            )
        ]
        if not wanted:
            continue
        if analyser is None:
            analyser = await get_or_create_analyser(
                session,
                kind='region_stage',
                name=NO_PROFILE_ANALYSER,
                version='0',
                params={'seed': 'copy'},
            )
        await reset_region_results(session, project, wanted, analyser)
        await apply(session, project, item_keys=wanted, context=context)


__all__ = ['region_parents', 'seed_copied']
