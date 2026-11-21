"""Reconcile a newer dataset version over an earlier import.

An image never carries two versions' labels: an item an earlier import wrote and this version no
longer has is removed, unless a person (or a holdout freeze) has touched it since. On the record
the removal is the undo of that item's import part: the import actors' live claims on it are
withdrawn, the rows carrying the earlier imports' ids are deleted, and the photo is attached
again, which deletes the item when nothing else holds it. Each step re-reads the item under its
lock, so a claim a person wrote after the decision keeps the item.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from src.config.project_context import current_project_key
from src.db.repos.import_rows import delete_import_rows
from src.db.repos.items import item_keys_by_crop_id, photo_keys_of_items
from src.db.repos.photos import lock_photos
from src.db.session import async_session_factory, project_tx
from src.domain.claim_builders import LiveOperation, withdraw_operation
from src.domain.claim_kinds import ActorKind, ClaimKind
from src.domain.ingest_class_sources import LABEL_IMPORT_CLASS_SOURCE
from src.services.config_store.bound_project import bound_project_id
from src.services.curation.dataset_import.item_labels import match_existing
from src.services.curation.dataset_import.record_write import plain
from src.services.record.attach import attach
from src.services.record.context import fold_context
from src.services.record.human import Act, write_chunk


if TYPE_CHECKING:
    from src.services.curation.dataset_import.context import ImportContext
    from src.services.curation.dataset_import.item_labels import ItemPlan
    from src.services.curation.dataset_import.scan import ScanEntry
    from src.services.record.human import Seen

ACTION = 'reconciled'


def reconcilable(item: dict[str, Any], import_id: str) -> bool:
    """An item only earlier imports wrote, and nothing since has touched: its class is an
    import's, no person labelled it, and it is not in the holdout."""
    ids = item.get('import_ids') or []
    return (
        bool(ids)
        and import_id not in ids
        and item.get('class_source') == LABEL_IMPORT_CLASS_SOURCE
        and 'human' not in str(item.get('label_source') or '')
        and not item.get('test_holdout')
    )


async def dropped_entries(
    ctx: ImportContext,
    existing: list[dict[str, Any]],
    entry: ScanEntry,
    plans: list[ItemPlan],
    *,
    image_id: str,
    prior: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Ledger entries (``{crop_id, action, import_ids}``) for every item this version drops. A
    box the dataset still has, even one mapped to ``skip``, keeps its item; so does a frame with
    no label file (it says nothing). Entries a crashed earlier attempt already recorded are
    carried over."""
    carried = [i for i in (prior or {}).get('items') or [] if i.get('action') == ACTION]
    if entry.label_state == 'unlabeled':
        return carried
    kept = {p.crop_id for p in plans}
    kept.update(
        str(m['crop_id'])
        for m in match_existing(existing, list(entry.boxes), image_id=image_id)
        if m is not None
    )
    have = {i['crop_id'] for i in carried}
    full = [
        {
            'crop_id': str(d['crop_id']),
            'action': ACTION,
            'import_ids': list(d.get('import_ids') or []),
        }
        for d in existing
        if str(d['crop_id']) not in kept
        and str(d['crop_id']) not in have
        and reconcilable(d, ctx.import_id)
    ]
    return [*carried, *full]


def _withdrawer(import_id: str, removed: set[str]) -> Any:
    def build(seen: Seen) -> Act:
        if not reconcilable(plain(seen), import_id):
            return Act()
        claims = seen.inputs.claims
        withdrawn = {c.withdraws_claim_id for c in claims if c.kind is ClaimKind.WITHDRAW}
        live = [
            c
            for c in claims
            if c.kind is not ClaimKind.WITHDRAW
            and c.claim_id not in withdrawn
            and c.actor_kind is not ActorKind.HUMAN
        ]
        removed.add(seen.view.crop_id)
        if not live:
            return Act()
        operation = LiveOperation(import_id, '', tuple(c.claim_id for c in live))
        return Act(claims=withdraw_operation(seen.view, operation, op_id=import_id))

    return build


async def remove_dropped(ctx: ImportContext, dropped: list[dict[str, Any]]) -> int:
    """Remove the dropped items that are still reconcilable on the fresh record; returns how many
    are gone. One transaction for the image's items."""
    if not dropped:
        return 0
    project = await bound_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        keys = await item_keys_by_crop_id(session, project, [d['crop_id'] for d in dropped])
        if not keys:
            return 0
        photos = await photo_keys_of_items(session, keys.values())
        await lock_photos(session, photos)
        context = await fold_context(session, project)
        removed: set[str] = set()
        await write_chunk(
            session,
            project,
            list(keys.values()),
            _withdrawer(ctx.import_id, removed),
            context=context,
            ranked=True,
        )
        earlier = _earlier_imports(dropped, removed)
        wanted = [keys[c] for c in removed if c in keys]
        for import_id in earlier:
            await delete_import_rows(session, import_id, wanted)
        attached = await attach(
            session, project, photos, {}, context, lock_key=current_project_key()
        )
    return len(attached.deleted)


def _earlier_imports(dropped: list[dict[str, Any]], removed: set[str]) -> list[uuid.UUID]:
    ids = {i for d in dropped if d['crop_id'] in removed for i in d.get('import_ids') or []}
    return sorted(uuid.UUID(str(i)) for i in ids)


__all__ = ['ACTION', 'dropped_entries', 'reconcilable', 'remove_dropped']
