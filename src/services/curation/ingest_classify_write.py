"""The one writer of the classifier's opinions, at ingest and by the ``classify`` reprocess, inside the caller's
``project_tx``.

An item's earlier row is deleted first and the new one inserted, so a row carries the time of its own answer (the
fold reads a frozen item a person moved only up to the freeze). An item of the frozen test holdout is left as it is,
row and all. An answer made from pixels the item no longer shows does not stay: the row goes, the item is folded
again and the photo waits for a ``classify`` run.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.db.repos.items import item_keys_of_photos, lock_items, photo_keys_of_items
from src.db.repos.reindex_reads import current_revisions
from src.db.repos.rerun_writes import delete_classifier_opinions, held_out_among
from src.db.repos.results import ResultWrite
from src.domain.embedding_spaces import Target
from src.services.curation.ingest_classify_items import classifier_opinion
from src.services.curation.ingest_policy import registry_name_index
from src.services.record.apply import apply


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection, Mapping

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.curation.ingest import CurationIngestService
    from src.services.curation.ingest_index import _Group
    from src.services.record.attach import AttachOutcome
    from src.services.record.context import FoldContext


def class_names(service: CurationIngestService) -> dict[str, tuple[int, str]]:
    """``{normalized name: (class_id, class_name)}`` a classifier's name is resolved against: the registry the service
    read, and the classes this ingest created from its detectors' names since."""
    return {**registry_name_index(service.registry), **service.ensured_classes}


async def replace_opinions(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    stale: Collection[int],
    answers: Mapping[int, Mapping[str, Any]],
    context: FoldContext,
) -> tuple[int, set[int]]:
    """Delete the earlier rows of the items in ``stale`` and in ``answers``, insert the rows of ``answers``
    (``item_key -> row`` without it) and fold the items that changed. Items of the frozen test holdout are skipped.

    Returns:
        How many rows were written, and the photos holding an item that lost its answer and got none.
    """
    keys = sorted({*stale, *answers})
    if not keys:
        return 0, set()
    # a fold ranks an item with the other items of its photo, so all of them are locked first, in key order
    photos = await photo_keys_of_items(session, keys)
    await lock_items(session, await item_keys_of_photos(session, photos))
    held = await held_out_among(session, keys)
    removed = await delete_classifier_opinions(session, [k for k in keys if k not in held])
    rows = [{'item_key': k, **row} for k, row in sorted(answers.items()) if k not in held]
    answered = {k for k in answers if k not in held}
    if changed := sorted({*removed, *answered}):
        await apply(
            session,
            project,
            results=[ResultWrite('class_opinions', rows)] if rows else [],
            item_keys=changed,
            context=context,
        )
    return len(rows), {photo for item, photo in removed.items() if item not in answered}


async def write_group_opinions(
    session: AsyncSession,
    project: uuid.UUID,
    service: CurationIngestService,
    context: FoldContext,
    group: _Group,
    attached: AttachOutcome,
    before: Mapping[int, int],
    classified: Mapping[int, int],
) -> set[int]:
    """Write the answers of a commit group after ``attach``. An item's earlier answer is stale when the classifier
    ran on its photo now, when its box moved since ``before`` (the box token of each item the group's stored photos
    had) or when its photo was edited in place. ``classified`` is the classifier's analyser of the photos it
    answered, by their place in the group.

    Returns:
        The places in the group of the photos that lost an answer and got none: they wait for a ``classify`` run.
    """
    names = class_names(service) if classified else {}
    stale: set[int] = set()
    answers: dict[int, dict[str, Any]] = {}
    for i, analyser in classified.items():
        if i not in group.photo_keys:
            continue
        p = group.prepared[i]
        for cid, item in zip(p.cids, p.items, strict=True):
            key = attached.item_keys[cid]
            stale.add(key)
            if item.classification is not None:
                answers[key] = classifier_opinion(item.classification, analyser, names)
    if before:
        now = await current_revisions(session, project, Target.ITEM, sorted(before))
        stale |= {k for k, token in before.items() if k in now and now[k] != token}
    if group.refreshed:
        kept = await item_keys_of_photos(session, [group.photo_keys[i] for i in group.refreshed])
        stale |= set(kept) - set(attached.created)
    _, lost = await replace_opinions(
        session, project, stale=stale, answers=answers, context=context
    )
    return {i for i, key in group.photo_keys.items() if key in lost}


__all__ = ['class_names', 'replace_opinions', 'write_group_opinions']
