"""The start of the region stage for the items an ingest created.

The region worker polls ``item_region_results`` for a pending status
(:func:`src.db.repos.region_results.pending_region_statement`), so an item that never gets one
never reaches the cascade. With a region profile active, every new item in the profile's scope
(``parent_classes``, :func:`~src.services.curation.item_doc.region_seed_status`) starts
``pending_detection`` under the ``region_stage`` analyser; with none, nothing is written. Only new
items are seeded, so a status the worker or a person already moved is never reset by a re-ingest.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.region_state import NO_PROFILE_ANALYSER
from src.db.repos.analysers import get_or_create_analyser
from src.db.repos.results import ResultWrite
from src.services.curation.item_doc import region_seed_status
from src.services.record.apply import apply


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.curation.item_doc import DetectedItem
    from src.services.record.apply import FoldContext


async def seed_region_stage(
    session: AsyncSession,
    project: uuid.UUID,
    created: Sequence[tuple[int, DetectedItem]],
    context: FoldContext,
) -> int:
    """Write the pending status of the new items (``(item key, detected item)`` pairs) the active
    region profile covers and fold them, so ``item_state.region_status`` shows it. Returns how many
    were seeded; no read or write when no profile covers any."""
    rows: list[dict[str, object]] = []
    keys: list[int] = []
    analyser: int | None = None
    for key, item in created:
        status = region_seed_status(item)
        if status is None:
            continue
        if analyser is None:
            analyser = await get_or_create_analyser(
                session,
                kind='region_stage',
                name=NO_PROFILE_ANALYSER,
                version='0',
                params={'seed': 'ingest'},
            )
        keys.append(key)
        rows.append({'item_key': key, 'analyser_id': analyser, 'status': status.value})
    if not keys:
        return 0
    await apply(
        session,
        project,
        results=[ResultWrite('item_region_results', rows)],
        item_keys=keys,
        context=context,
    )
    return len(keys)
