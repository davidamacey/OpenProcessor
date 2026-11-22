"""Reconcile a newer dataset version over an earlier import.

An image never carries two versions' labels: an item an earlier import wrote and this version no
longer has is removed, unless a person (or a holdout freeze) has touched it since. On the record
the removal is one ``excluded`` claim (``import_dropped``) by the NEW import under its own
operation. The earlier import's claims and rows are not touched, so the undo of the newer import,
which withdraws its own claims, brings the item back (15a section 3.5). Each step re-reads the item
under its lock, so a claim a person wrote after the decision keeps the item.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.db.repos.items import item_keys_by_crop_id, photo_keys_of_items
from src.db.repos.photo_locks import lock_photos
from src.db.session import async_session_factory, project_tx
from src.domain.claim_builders_import import import_dropped
from src.domain.ingest_class_sources import LABEL_IMPORT_CLASS_SOURCE
from src.services.config_store.bound_project import bound_project_id
from src.services.curation.dataset_import.item_labels import match_existing
from src.services.curation.dataset_import.record_write import ensure_operation, plain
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
    import's, no person labelled it, it is not excluded and not in the holdout. An item this
    import already removed names this import in ``import_ids`` and so is not reconcilable again."""
    ids = item.get('import_ids') or []
    return (
        bool(ids)
        and import_id not in ids
        and item.get('class_source') == LABEL_IMPORT_CLASS_SOURCE
        and 'human' not in str(item.get('label_source') or '')
        and not item.get('test_holdout')
        and not item.get('excluded')
        and not item.get('person_owns')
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
    """Ledger entries (``{crop_id, action}``) for every item this version drops. A box the dataset
    still has, even one mapped to ``skip``, keeps its item; so does a frame with no label file (it
    says nothing). Entries a crashed earlier attempt already recorded are carried over."""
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
        {'crop_id': str(d['crop_id']), 'action': ACTION}
        for d in existing
        if str(d['crop_id']) not in kept
        and str(d['crop_id']) not in have
        and reconcilable(d, ctx.import_id)
    ]
    return [*carried, *full]


def _remover(import_id: str, removed: set[str]) -> Any:
    """The builder of the removal: an item still reconcilable on the fresh record gets the
    exclusion; one this import already excluded (a redone image) is counted and left as it is."""

    def build(seen: Seen) -> Act:
        item = plain(seen)
        if import_id in item['import_ids'] and item['excluded']:
            removed.add(seen.view.crop_id)
            return Act()
        if not reconcilable(item, import_id):
            return Act()
        removed.add(seen.view.crop_id)
        return Act(claims=import_dropped(seen.view, import_id=import_id, op_id=import_id))

    return build


async def remove_dropped(ctx: ImportContext, dropped: list[dict[str, Any]]) -> int:
    """Exclude the dropped items that are still reconcilable on the fresh record; returns how many
    are removed. One transaction for the image's items."""
    if not dropped:
        return 0
    await ensure_operation(ctx)
    project = await bound_project_id()
    removed: set[str] = set()
    async with async_session_factory()() as session, project_tx(session, project):
        keys = await item_keys_by_crop_id(session, project, [d['crop_id'] for d in dropped])
        if not keys:
            return 0
        await lock_photos(session, await photo_keys_of_items(session, keys.values()))
        await write_chunk(
            session,
            project,
            list(keys.values()),
            _remover(ctx.import_id, removed),
            context=await fold_context(session, project),
            ranked=True,
        )
    return len(removed)


__all__ = ['ACTION', 'dropped_entries', 'reconcilable', 'remove_dropped']
