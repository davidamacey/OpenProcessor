"""Attach: the step before the fold that decides which items a photo has (15a sections 3.4, 4.1 and 7).

``attach`` is the only writer of the existence of ``items`` rows. Ingest, re-detect, an open-vocabulary
run and an import reconcile call it with the objects a run found on some photos; it

1. locks the photos ``FOR NO KEY UPDATE`` in key order (rank 5 of the lock order);
2. reads each photo's item and box claims and matches them, per item, to the found objects
   (:func:`src.domain.claim_match.match_items`): an object that took a claim group becomes the item
   with the group's id, so a touched item keeps its wire id across detector versions; a group with no
   object and a live asserting claim becomes an item from its claims; a group of dormant kinds waits;
3. inserts the items that do not exist yet;
4. folds every item of the photos through :func:`src.services.record.apply.apply` with
   ``photo_scope=True`` (rank 6, the items: taken inside, or just before when an object carries a
   class opinion, to read the test holdout under the lock), with the found objects' detection rows
   and the other result rows the caller gives;
5. deletes the identity rows of the items ``apply`` reports vanished (neither a detection nor a live
   asserting claim), with their vectors in the project's item spaces and their boxes' vectors in its
   box spaces (15a section 6.1: the vector tables have no foreign key to their subject; the boxes
   themselves go with the item by cascade).

A run that replaces earlier results (a re-detect) removes the rows it replaces before it calls
``attach``; the fold of every item of the photos then finds the items that lost their last detection.
``attach`` never commits: it runs inside the caller's ``project_tx``. It takes no lock below rank 5;
a caller that needs the imohash locks (rank 3, ingest) takes them first.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.db.repos.claims import load_subject_claims_of_photos
from src.db.repos.embedding_spaces import list_spaces
from src.db.repos.items import (
    NewItem,
    delete_items,
    insert_items,
    item_keys_by_crop_id,
    item_keys_of_photos,
    lock_items,
)
from src.db.repos.photo_locks import lock_photos
from src.db.repos.photos import load_photos
from src.db.repos.rerun_writes import dated_at_write, held_out_among, opinion_sources
from src.db.repos.results import ResultWrite
from src.db.repos.vectors import delete_box_vectors_of_items, delete_vectors
from src.domain.claim_match import DetectionRef, match_items
from src.domain.embedding_spaces import Target
from src.services.near_duplicates.pending import enqueue_keys
from src.services.record.apply import apply


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.claim_payloads import Box4
    from src.services.record.apply import ApplyOutcome, FoldContext

# The spaces whose subject is an item: their vectors go with the item's identity row.
ITEM_TARGETS = frozenset({Target.ITEM, Target.ITEM_TEXT})


class AttachInputError(ValueError):
    """Found objects that cannot be attached: a photo named twice, or one object id twice."""


@dataclass(frozen=True)
class FoundObject:
    """One object a run found on a photo.

    ``detection`` is its ``detections`` row without the keys (``project_id``, ``photo_key`` and
    ``item_key`` are added here); ``results`` holds the rows of other result tables that belong to its
    item (``class_opinions``, ``item_region_results``), by table, without ``item_key``. Rows of one
    table share their columns across every object of the call."""

    crop_id: str
    bbox: Box4
    detection: Mapping[str, Any]
    results: Mapping[str, Sequence[Mapping[str, Any]]] = field(default_factory=dict)


@dataclass(frozen=True)
class AttachOutcome:
    item_keys: dict[str, int]
    """Each found object's own id to the key of the item it is attached to."""
    item_ids: dict[str, str]
    """Each found object's own id to the wire id of its item (the object's id, or the claim group's
    id the object took)."""
    created: tuple[int, ...]
    """Items inserted now, in key order: the found objects' new items and items made from claims."""
    deleted: tuple[int, ...]
    """Items whose identity rows were deleted: the fold found neither a detection nor a live
    asserting claim."""
    missing_photos: tuple[int, ...]
    """Photos named that no longer exist (erased meanwhile): nothing was attached to them."""
    frame_mismatch: tuple[tuple[int, str], ...]
    """(photo, claim group) pairs made in another decode frame: dormant, reported (fail closed)."""
    applied: ApplyOutcome


def _check_input(photo_keys: Sequence[int], found: Mapping[int, Sequence[FoundObject]]) -> None:
    if len(set(photo_keys)) != len(photo_keys):
        raise AttachInputError('a photo is named twice')
    stray = sorted(set(found) - set(photo_keys))
    if stray:
        raise AttachInputError(f'objects found on photos that are not attached: {stray}')
    ids = [o.crop_id for objects in found.values() for o in objects]
    if len(set(ids)) != len(ids):
        raise AttachInputError('an object id is named twice')


@dataclass
class _Plan:
    item_of_object: dict[str, str] = field(default_factory=dict)
    """Found object id to the wire id of its item."""
    from_claims: list[tuple[int, str]] = field(default_factory=list)
    """(photo, group id) of items made from claims alone."""
    frame_mismatch: list[tuple[int, str]] = field(default_factory=list)


async def _match(
    session: AsyncSession,
    project: uuid.UUID,
    photos: Sequence[int],
    found: Mapping[int, Sequence[FoundObject]],
) -> _Plan:
    frames = {p.photo_key: p.frame for p in await load_photos(session, project, photos)}
    claims = await load_subject_claims_of_photos(session, photos)
    plan = _Plan()
    for photo in photos:
        objects = found.get(photo, ())
        result = match_items(
            frames[photo],
            [DetectionRef(o.crop_id, o.bbox) for o in objects],
            claims.get(photo, ()),
        )
        took = {det: group for group, det in result.matched.items()}
        for obj in objects:
            plan.item_of_object[obj.crop_id] = took.get(obj.crop_id, obj.crop_id)
        plan.from_claims.extend((photo, group) for group in result.created)
        plan.frame_mismatch.extend((photo, group) for group in result.frame_mismatch)
    return plan


async def _ensure_items(
    session: AsyncSession, project: uuid.UUID, wanted: Sequence[NewItem]
) -> tuple[dict[str, int], tuple[int, ...]]:
    """The key of every wanted item, inserting the ones that do not exist; and the keys inserted.
    The photos are locked, and only attach creates or deletes items, so nothing changes between the
    read and the insert."""
    existing = await item_keys_by_crop_id(session, project, [i.crop_id for i in wanted])
    inserted = await insert_items(
        session, project, [i for i in wanted if i.crop_id not in existing]
    )
    return {**existing, **inserted}, tuple(sorted(inserted.values()))


@dataclass(frozen=True)
class _Held:
    """What the frozen test holdout keeps of the class opinions of one attach."""

    items: frozenset[int] = frozenset()
    answered: frozenset[tuple[int, str]] = frozenset()
    """``(item key, source)`` of each opinion those items already have."""


async def _held_opinions(
    session: AsyncSession,
    photos: Sequence[int],
    found: Mapping[int, Sequence[FoundObject]],
    item_keys: Mapping[str, int],
) -> _Held:
    """The items of the frozen test holdout among those the found objects give a class opinion, and the opinions
    they have. The items of the photos are locked first (as :func:`apply` locks them), so no freeze lands between
    these reads and the write."""
    opined = {
        item_keys[obj.crop_id]
        for objects in found.values()
        for obj in objects
        if obj.results.get('class_opinions')
    }
    if not opined:
        return _Held()
    await lock_items(session, await item_keys_of_photos(session, photos))
    held = await held_out_among(session, sorted(opined))
    return _Held(frozenset(held), frozenset(await opinion_sources(session, sorted(held))))


def _result_writes(
    found: Mapping[int, Sequence[FoundObject]], item_keys: Mapping[str, int], held: _Held
) -> list[ResultWrite]:
    """The found objects' detection rows and their items' other result rows, one write per table. An opinion an item
    of the holdout already has stays as it is: an upsert keeps a row's first time, so a later answer written over it
    would read as one made before the freeze. Its first answer of a source replaces nothing and is written in a
    write of its own, dated as it lands: after the freeze, so the fold leaves it out while the freeze stands."""
    tables: dict[str, list[Mapping[str, Any]]] = {}
    first: list[Mapping[str, Any]] = []
    for photo, objects in sorted(found.items()):
        for obj in objects:
            key = item_keys[obj.crop_id]
            tables.setdefault('detections', []).append(
                {**obj.detection, 'photo_key': photo, 'item_key': key}
            )
            for table, rows in obj.results.items():
                if table == 'class_opinions' and key in held.items:
                    first += [
                        dated_at_write({**row, 'item_key': key})
                        for row in rows
                        if (key, row['source']) not in held.answered
                    ]
                    continue
                tables.setdefault(table, []).extend({**row, 'item_key': key} for row in rows)
    writes = [ResultWrite(table, rows) for table, rows in tables.items()]
    return [*writes, ResultWrite('class_opinions', first)] if first else writes


async def _delete_vanished(
    session: AsyncSession, project: uuid.UUID, lock_key: int, vanished: Sequence[int]
) -> tuple[int, ...]:
    if not vanished:
        return ()
    spaces = await list_spaces(session, project, live_only=True)
    await delete_vectors(
        session, lock_key, [s for s in spaces if s.target in ITEM_TARGETS], vanished
    )
    await delete_box_vectors_of_items(
        session, lock_key, [s for s in spaces if s.target is Target.BOX], vanished
    )
    await delete_items(session, vanished)
    # An item has no foreign key to the runs that group it (a member is a bare key), so its groups
    # learn of the delete from a pending row: the next rescore drops the member and regroups.
    await enqueue_keys(session, project, 'item', vanished, 'deleted')
    return tuple(sorted(vanished))


async def attach(
    session: AsyncSession,
    project: uuid.UUID,
    photo_keys: Sequence[int],
    detections: Mapping[int, Sequence[FoundObject]],
    context: FoldContext,
    *,
    lock_key: int,
    results: Sequence[ResultWrite] = (),
    capture: Sequence[Mapping[str, Any]] = (),
) -> AttachOutcome:
    """Attach the objects found on ``photo_keys`` (by photo; a photo with none is still folded, so
    an item that lost its last detection goes) and fold every item of those photos.

    ``results`` are further result rows the caller keys itself (``photo_derivatives`` by photo);
    ``capture`` goes to :func:`apply` unchanged. ``lock_key`` names the project's vector tables.
    ``context`` comes from :func:`src.services.record.context.fold_context`."""
    _check_input(photo_keys, detections)
    present = await lock_photos(session, photo_keys)
    missing = tuple(sorted(set(photo_keys) - set(present)))
    found = {p: detections[p] for p in present if p in detections}
    plan = await _match(session, project, present, found)

    wanted = [
        NewItem(photo, plan.item_of_object[obj.crop_id])
        for photo, objects in sorted(found.items())
        for obj in objects
    ] + [NewItem(photo, group) for photo, group in plan.from_claims]
    by_crop, created = await _ensure_items(session, project, wanted)
    item_keys = {oid: by_crop[iid] for oid, iid in plan.item_of_object.items()}

    held = await _held_opinions(session, present, found, item_keys)
    applied = await apply(
        session,
        project,
        results=[*_result_writes(found, item_keys, held), *results],
        capture=capture,
        # every item of the photos: one that lost its last detection is folded and goes
        item_keys=await item_keys_of_photos(session, present),
        context=context,
        photo_scope=True,
    )
    deleted = await _delete_vanished(session, project, lock_key, applied.vanished)
    return AttachOutcome(
        item_keys=item_keys,
        item_ids=dict(plan.item_of_object),
        created=created,
        deleted=deleted,
        missing_photos=missing,
        frame_mismatch=tuple(plan.frame_mismatch),
        applied=applied,
    )
