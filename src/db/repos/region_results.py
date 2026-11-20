"""The region stage's write: replace an item's machine boxes, keep their ids, upsert the results (15a section 7, T3).

A re-run finds boxes again; a person's claims name boxes by id, so a box that is still there keeps its
id (the same box when the overlap with an old machine box, or with the box a claim saw or moved, reaches
``LABEL_IOU_MATCH``: :func:`src.domain.claim_match.match_boxes`). A new box gets the next id of the item's
``box_seq``, which never decreases. ``items.region_seq`` grows by one per write, so ``region_revision``
changes and a person who held the old list gets a 409. Nothing here reads a lock: a claim is a claim row,
and the fold puts every claim above every machine result, so the person's box survives the write (R5).

The replacement runs in the caller's transaction (``project_tx``). It returns the result rows; the caller
(``src/db`` may not import a service) passes them to ``apply``, which folds the items and stores their state rows. Box vectors are written afterwards by
:func:`src.db.repos.vectors.replace_box_vectors`, from the keys returned here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import ARRAY, BigInteger, Integer, bindparam, delete, select, text

from src.db.models.boxes import RegionBox
from src.db.models.items import Item
from src.db.repos.claims import load_claims_for_items
from src.db.repos.items import lock_items
from src.db.repos.results import ResultWrite
from src.db.repos.upserts import any_of
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_layers import split_claims
from src.domain.claim_match import BoxRef, match_boxes


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.claim_payloads import Box4
    from src.domain.claims import Claim


@dataclass(frozen=True)
class NewBox:
    """A box the region stage found. ``texts`` are ``box_texts`` rows without ``box_key`` and ``project_id``
    (``reader``, ``analyser_id``, ``text``, ...)."""

    bbox: Box4
    state: str
    score: float | None = None
    detector: str | None = None
    detector_version: str | None = None
    source: str | None = None
    confidence: str | None = None
    rejection_reason: str | None = None
    texts: Sequence[Mapping[str, Any]] = ()


@dataclass(frozen=True)
class RegionItemResult:
    """What one run found for one item: its boxes, and the rows of the item-level tables
    (``item_region_results``, ``class_opinions``, ...) that name ``item_key``."""

    item_key: int
    analyser_id: int
    boxes: Sequence[NewBox]
    results: Sequence[ResultWrite] = ()


@dataclass(frozen=True)
class IdPlan:
    ids: tuple[str, ...]
    """One id per new box, in the order of the new boxes."""
    box_seq: int
    """The item's ``box_seq`` after the write."""
    stale: tuple[str, ...]
    """Old machine box ids no new box took: their rows go."""


@dataclass(frozen=True)
class RegionPrepared:
    writes: list[ResultWrite]
    """The rows of every table (``apply`` orders parents first): ``apply(results=writes, item_keys=item_keys)``."""
    item_keys: list[int]
    """The items locked and planned, ascending."""
    skipped: tuple[int, ...]
    """Items deleted while the worker decided."""


def _id_number(box_id: str) -> int:
    digits = box_id[1:] if box_id.startswith('b') else ''
    return int(digits) if digits.isdigit() else 0


def claimed_boxes(claims: Sequence[Claim]) -> dict[str, list[Box4 | None]]:
    """Per box id a person's live claims name: the box as shown and the box as moved. A box a person
    made owns its own id (``box_seq`` never reuses one), so only machine boxes are listed."""
    groups: dict[str, list[Claim]] = {}
    for claim in split_claims(claims).live:
        if claim.subject.box_id is not None:
            groups.setdefault(claim.subject.box_id, []).append(claim)
    out: dict[str, list[Box4 | None]] = {}
    for box_id, group in groups.items():
        if any(c.kind is ClaimKind.BOX_CREATED for c in group):
            continue
        moved = [
            c.payload.bbox
            for c in group
            if c.kind is ClaimKind.BOX_MOVED and hasattr(c.payload, 'bbox')
        ]
        out[box_id] = [group[-1].subject.bbox, moved[-1] if moved else None]
    return out


def plan_box_ids(
    old: Mapping[str, Box4],
    claimed: Mapping[str, Sequence[Box4 | None]],
    new: Sequence[Box4],
    *,
    box_seq: int,
    taken: Sequence[str] = (),
) -> IdPlan:
    """Ids for ``new`` boxes. ``old`` are the machine boxes now stored, ``claimed`` what claims name,
    ``taken`` ids that live elsewhere in the item (an import's boxes) and are never reused."""
    candidates: dict[str, list[Box4 | None]] = {bid: [box] for bid, box in old.items()}
    for bid, boxes in claimed.items():
        candidates.setdefault(bid, []).extend(boxes)
    provisional = [BoxRef(f'new{n}', box) for n, box in enumerate(new)]
    mapping = match_boxes(candidates, provisional)
    # One id per box: a claim id another id's box already took (a re-run replaced it) is not given twice.
    given: dict[str, str] = {}
    for bid in sorted(mapping, key=lambda b: (b not in old, b)):
        given.setdefault(mapping[bid], bid)
    top = max([box_seq, *(map(_id_number, (*old, *claimed, *taken)))])
    ids: list[str] = []
    for ref in provisional:
        if ref.box_id in given:
            ids.append(given[ref.box_id])
        else:
            top += 1
            ids.append(f'b{top}')
    kept = set(ids)
    return IdPlan(tuple(ids), top, tuple(sorted(b for b in old if b not in kept)))


_BUMP = text(
    """
    UPDATE items SET box_seq = v.box_seq, region_seq = items.region_seq + 1
    FROM unnest(:keys, :seqs) AS v(item_key, box_seq)
    WHERE items.item_key = v.item_key
    """
).bindparams(
    bindparam('keys', type_=ARRAY(BigInteger())), bindparam('seqs', type_=ARRAY(Integer()))
)


async def _machine_boxes(
    session: AsyncSession, keys: Sequence[int]
) -> dict[int, dict[str, tuple[int, Box4]]]:
    """Per item, the stored machine boxes as ``{box_id: (box_key, bbox)}`` (``uq_region_boxes_item_box``);
    an import's proposed boxes belong to the import and are left alone."""
    rows = await session.execute(
        select(RegionBox.item_key, RegionBox.box_id, RegionBox.box_key, RegionBox.bbox).where(
            any_of(RegionBox.item_key, keys), RegionBox.import_id.is_(None)
        )
    )
    out: dict[int, dict[str, tuple[int, Box4]]] = {k: {} for k in keys}
    for r in rows:
        out[r.item_key][r.box_id] = (r.box_key, tuple(r.bbox))
    return out


async def _import_box_ids(session: AsyncSession, keys: Sequence[int]) -> dict[int, list[str]]:
    rows = await session.execute(
        select(RegionBox.item_key, RegionBox.box_id).where(
            any_of(RegionBox.item_key, keys), RegionBox.import_id.is_not(None)
        )
    )
    out: dict[int, list[str]] = {}
    for r in rows:
        out.setdefault(r.item_key, []).append(r.box_id)
    return out


def _writes(
    items: Sequence[RegionItemResult], plans: Mapping[int, IdPlan], region_seqs: Mapping[int, int]
) -> list[ResultWrite]:
    box_rows: list[dict[str, Any]] = []
    text_rows: list[dict[str, Any]] = []
    by_table: dict[str, list[Mapping[str, Any]]] = {}
    for item in items:
        plan = plans[item.item_key]
        for box_id, box in zip(plan.ids, item.boxes, strict=True):
            box_rows.append(
                {
                    'item_key': item.item_key,
                    'box_id': box_id,
                    'analyser_id': item.analyser_id,
                    'region_seq': region_seqs[item.item_key],
                    'bbox': list(box.bbox),
                    'state': box.state,
                    'score': box.score,
                    'detector': box.detector,
                    'detector_version': box.detector_version,
                    'source': box.source,
                    'confidence': box.confidence,
                    'rejection_reason': box.rejection_reason,
                }
            )
            text_rows += [{'item_key': item.item_key, 'box_id': box_id, **t} for t in box.texts]
        for write in item.results:
            by_table.setdefault(write.table, []).extend(write.rows)
    writes = [ResultWrite(table, rows) for table, rows in by_table.items()]
    return [*writes, ResultWrite('region_boxes', box_rows), ResultWrite('box_texts', text_rows)]


async def prepare_region_write(
    session: AsyncSession, items: Sequence[RegionItemResult]
) -> RegionPrepared:
    """Replace the machine boxes of every item and build the rows ``apply`` upserts with its results.

    One read per table for the whole batch (item rows, stored boxes, claims, import boxes), one
    ``UPDATE`` of the sequences, one ``DELETE`` of the stale boxes. The item locks are taken here in
    ascending key order (``apply`` takes them again, which costs nothing), so the ids are planned against
    the boxes and claims no other writer can change meanwhile.
    """
    locked = await lock_items(session, [i.item_key for i in items])
    live = [i for i in sorted(items, key=lambda i: i.item_key) if i.item_key in set(locked)]
    skipped = tuple(sorted({i.item_key for i in items} - set(locked)))
    keys = [i.item_key for i in live]
    if not keys:
        return RegionPrepared([], [], skipped)
    seqs = {
        r.item_key: (r.box_seq, r.region_seq)
        for r in await session.execute(
            select(Item.item_key, Item.box_seq, Item.region_seq).where(any_of(Item.item_key, keys))
        )
    }
    stored = await _machine_boxes(session, keys)
    imported = await _import_box_ids(session, keys)
    claims = await load_claims_for_items(session, keys)
    plans = {
        i.item_key: plan_box_ids(
            {bid: box for bid, (_k, box) in stored[i.item_key].items()},
            claimed_boxes(claims[i.item_key]),
            [b.bbox for b in i.boxes],
            box_seq=seqs[i.item_key][0],
            taken=imported.get(i.item_key, ()),
        )
        for i in live
    }
    stale_keys = [
        stored[k][bid][0] for k, plan in plans.items() for bid in plan.stale if bid in stored[k]
    ]
    if stale_keys:
        await session.execute(delete(RegionBox).where(any_of(RegionBox.box_key, stale_keys)))
    await session.execute(_BUMP, {'keys': keys, 'seqs': [plans[k].box_seq for k in keys]})
    region_seqs = {k: seqs[k][1] + 1 for k in keys}
    return RegionPrepared(_writes(live, plans, region_seqs), keys, skipped)


__all__ = [
    'IdPlan',
    'NewBox',
    'RegionItemResult',
    'RegionPrepared',
    'claimed_boxes',
    'plan_box_ids',
    'prepare_region_write',
]
