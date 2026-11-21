"""The durable record of an import's frozen test split: written once
when the import finishes as a ``holdout_freezes`` row that is not current, never replacing the
curated freeze."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from src.db.session import async_session_factory
from src.domain import claim_builders_import
from src.domain.fold_class import freeze_machine_class
from src.services.curation.holdout import forget_freeze, record_standing_freeze
from src.services.record.human import Act


if TYPE_CHECKING:
    from src.domain.fold_state import FoldSettings
    from src.domain.results import RegistrySnapshot
    from src.services.curation.dataset_import.context import ImportContext
    from src.services.record.human import Seen

_HOLDOUT_ACTIONS = frozenset({'created', 'updated', 'standalone', 'parent', 'proposal'})


def freeze_act(
    ctx: ImportContext,
    seen: Seen,
    *,
    op_id: str,
    registry: RegistrySnapshot,
    settings: FoldSettings,
) -> Act:
    """The import holds a ``test``-frame item out: one ``holdout_frozen`` claim of the import
    actor, after the import's other claims on the item. An item already held out is left as it is
    (a later freeze changes nothing)."""
    if seen.state.holdout:
        return Act()
    machine = freeze_machine_class(seen.inputs, registry, settings)
    return Act(
        claim_builders_import.import_holdout_freeze(
            seen.view, import_id=ctx.import_id, machine_class=machine, op_id=op_id
        )
    )


async def persist_import_freeze(ctx: ImportContext, test_split: dict[str, Any]) -> uuid.UUID | None:
    """Record every item the import put on a ``test`` frame as holdout."""
    crop_ids = sorted(
        {
            item['crop_id']
            async for row in ctx.ledger.rows(statuses=('written',))
            if row.get('split') == 'test'
            for item in row.get('items') or []
            if item.get('action') in _HOLDOUT_ACTIONS
        }
    )
    if not crop_ids:
        return None
    async with async_session_factory()() as session:
        row = await record_standing_freeze(
            session,
            crop_ids=crop_ids,
            cohort_spec={
                'kind': 'import',
                'import_id': ctx.import_id,
                'source_sha': ctx.source_sha,
                **test_split,
            },
            per_class_counts={},
            source=f'import:{ctx.import_id}',
            frozen_by='import',
        )
    return row.id


async def mark_freeze_undone(freeze_record: str | None) -> None:
    """Drop the freeze row of an undone import: its items are no longer held out."""
    if freeze_record:
        async with async_session_factory()() as session:
            await forget_freeze(session, uuid.UUID(freeze_record))


__all__ = ['freeze_act', 'mark_freeze_undone', 'persist_import_freeze']
