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

from sqlalchemy import (
    ARRAY,
    BigInteger,
    Integer,
    Text,
    and_,
    bindparam,
    cast,
    delete,
    func,
    literal,
    select,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, aggregate_order_by

from src.config.region_state import RegionStatus
from src.db.models.boxes import RegionBox
from src.db.models.classes import ProjectClass
from src.db.models.item_state import ItemStateRow
from src.db.models.items import Detection, Item, ItemRegionResult
from src.db.models.jobs import Job, JobItem
from src.db.models.photos import Photo
from src.db.repos.claims import load_claims_for_items
from src.db.repos.items import in_parent_classes, lock_items
from src.db.repos.results import ResultWrite
from src.db.repos.upserts import any_of
from src.domain import job_states, region_boxes as box_elements
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_layers import split_claims
from src.domain.claim_match import BoxRef, match_boxes
from src.domain.storage_keys import make_key
from src.domain.wire_ids import to_uuid, to_wire


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy import Select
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
    sharpness: float | None = None
    """The Laplacian variance of the box, as ``detections.blur_lap_var``; ``None`` when not measured."""
    exposure_dark: float | None = None
    exposure_bright: float | None = None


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
    ``taken`` ids that live elsewhere in the item (an import's boxes) and are never reused: not for a
    new box, and not through a claim a person made on the import's box (a machine box at the same
    place would take its id and the write would overwrite the import's stored row)."""
    candidates: dict[str, list[Box4 | None]] = {bid: [box] for bid, box in old.items()}
    for bid, boxes in claimed.items():
        if bid not in taken:
            candidates.setdefault(bid, []).extend(boxes)
    provisional = [BoxRef(f'new{n}', box) for n, box in enumerate(new)]
    mapping = match_boxes(candidates, provisional)
    # One id per box: a claim id another id's box already took (a re-run replaced it) is not given twice.
    given: dict[str, str] = {}
    for bid in sorted(mapping, key=lambda b: (b not in old, b)):
        given.setdefault(mapping[bid], bid)
    top = max([box_seq, *(map(box_elements.box_id_number, (*old, *claimed, *taken)))])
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
                    'sharpness': box.sharpness,
                    'exposure_dark': box.exposure_dark,
                    'exposure_bright': box.exposure_bright,
                }
            )
            text_rows += [{'item_key': item.item_key, 'box_id': box_id, **t} for t in box.texts]
        for write in item.results:
            by_table.setdefault(write.table, []).extend(write.rows)
    writes = [ResultWrite(table, rows) for table, rows in by_table.items()]
    return [*writes, ResultWrite('region_boxes', box_rows), ResultWrite('box_texts', text_rows)]


async def current_statuses(session: AsyncSession, keys: Sequence[int]) -> dict[int, str | None]:
    """The stored region status of each item (``None``: no row yet). Read under the item locks, it is
    what a worker's result was computed against: a result for a status the item has left is dropped."""
    rows = await session.execute(
        select(ItemRegionResult.item_key, ItemRegionResult.status).where(
            any_of(ItemRegionResult.item_key, keys)
        )
    )
    out: dict[int, str | None] = dict.fromkeys(keys)
    out.update({r.item_key: r.status for r in rows})
    return out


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
            box_seq=box_elements.box_seq_floor(seqs[i.item_key][0], claims[i.item_key]),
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


ASSIST_RUN_KIND = 'assist_run'
"""The job kind of an assist run (``services.curation.assist.job.KIND``): its ``job_items`` name the
items it re-queued and its params' ``verify`` is how the worker verifies them."""
_PENDING = (RegionStatus.PENDING_DETECTION.value, RegionStatus.PENDING_VERIFICATION.value)
_BOX_COLUMNS = (
    'box_id', 'bbox', 'state', 'score', 'detector', 'detector_version', 'source', 'confidence',
    'rejection_reason',
)  # fmt: skip


@dataclass(frozen=True)
class PendingRegionItem:
    """An item the region stage owes a pass, with what the worker decides it by: the photo it reads
    (``storage_key``), the item's box in it, its class as the fold holds it, its stored machine boxes
    (an import's proposed boxes belong to the import and are not listed)."""

    item_key: int
    crop_id: str
    image_id: str
    storage_key: str
    bbox: Box4
    status: str
    class_name: str | None
    proposal_name: str | None
    class_source: str | None
    class_confidence: float | None
    class_validated: bool
    holdout: bool
    region_revision: int
    box_seq: int
    run_verify: str | None
    boxes: tuple[box_elements.RegionBox, ...]


def pending_region_statement(
    project_id: uuid.UUID,
    *,
    limit: int,
    busy: Sequence[str] = (),
    parent_classes: Sequence[str] = (),
) -> Select[*tuple[Any, ...]]:
    """The worker's poll (15b row 49, P14): pending ``item_region_results`` by the partial index
    ``ix_item_region_results_pending`` in ``item_key`` order, the in-flight crops (``busy``) left
    out, joined by key to ``item_state``, ``items`` and ``photos``. The stored boxes come with each
    row (``uq_region_boxes_item_box``), the proposal name by ``uq_detections_item_analyser``. With
    ``parent_classes`` only items whose class or detector proposal is one of them, lower case, as
    ``pending_region_counts_statement`` counts them. ``run_verify`` is the ``verify`` param of the
    project's non-terminal assist job that holds the item in ``job_items`` (the unique
    ``(job_id, item_id)`` key; the item's wire id), unless the item's last region write
    (``detected_at``) came after that job started: the choice is spent by the write."""
    # The page of items is read first, with the wire id of each item as a column of its own; the three
    # per-row reads below take their keys from that page. The wire id is ``replace(crop_id::text, ...)``,
    # and ``replace`` is not leakproof: as an index condition on ``job_items`` (whose policy reads
    # ``jobs``) it cannot run below the policy, the unique ``(job_id, item_id)`` key goes unused and every
    # polled item reads the whole job. A plain column equality is leakproof. ``LIMIT`` keeps the planner
    # from folding the expression back into the join
    # (https://www.postgresql.org/docs/18/ddl-rowsecurity.html, ``LEAKPROOF`` in
    # https://www.postgresql.org/docs/18/sql-createfunction.html).
    page_query: Select[*tuple[Any, ...]] = (
        select(
            ItemRegionResult.item_key,
            ItemRegionResult.status,
            ItemRegionResult.detected_at,
            Item.crop_id,
            func.replace(cast(Item.crop_id, Text), '-', '').label('wire_id'),
            Item.box_seq,
            ItemStateRow.bbox,
            ItemStateRow.class_source,
            ItemStateRow.class_confidence,
            ItemStateRow.class_validated,
            ItemStateRow.holdout,
            ItemStateRow.region_revision,
            ProjectClass.name.label('class_name'),
            Photo.image_id,
            Photo.storage_key,
        )
        .select_from(ItemRegionResult)
        .join(Item, Item.item_key == ItemRegionResult.item_key)
        .join(ItemStateRow, ItemStateRow.item_key == ItemRegionResult.item_key)
        .join(Photo, Photo.photo_key == ItemStateRow.photo_key)
        .outerjoin(
            ProjectClass,
            and_(
                ProjectClass.project_id == ItemStateRow.project_id,
                ProjectClass.class_id == ItemStateRow.class_id,
            ),
        )
        .where(
            ItemRegionResult.project_id == project_id,
            ItemRegionResult.status.in_(
                bindparam('pending', list(_PENDING), expanding=True, literal_execute=True)
            ),
        )
        .order_by(ItemRegionResult.item_key)
        .limit(limit)
    )
    if busy:
        page_query = page_query.where(~any_of(Item.crop_id, sorted({to_uuid(c) for c in busy})))
    if parent_classes:
        page_query = page_query.where(
            in_parent_classes(project_id, [p.lower() for p in parent_classes])
        )
    page = page_query.subquery('page')
    box = func.jsonb_build_object(
        *(part for name in _BOX_COLUMNS for part in (literal(name), getattr(RegionBox, name)))
    )
    boxes = (
        select(
            func.coalesce(
                func.jsonb_agg(aggregate_order_by(box, RegionBox.box_key)),
                literal([], type_=JSONB),
            )
        )
        .where(RegionBox.item_key == page.c.item_key, RegionBox.import_id.is_(None))
        .scalar_subquery()
    )
    proposal = (
        select(Detection.proposal_name)
        .where(Detection.item_key == page.c.item_key, Detection.proposal_name.is_not(None))
        .order_by(Detection.detection_key)
        .limit(1)
        .scalar_subquery()
    )
    run_verify = (
        select(Job.params['verify'].astext)
        .join(JobItem, JobItem.job_id == Job.id)
        .where(
            Job.project_id == project_id,
            Job.kind == ASSIST_RUN_KIND,
            Job.status.in_(sorted(job_states.ACTIVE)),
            Job.started_at.is_not(None),
            JobItem.item_id == page.c.wire_id,
            page.c.detected_at <= Job.started_at,
        )
        .order_by(Job.created_at.desc())
        .limit(1)
        .scalar_subquery()
    )
    statement: Select[*tuple[Any, ...]] = select(
        *(c for c in page.c if c.name not in ('wire_id', 'detected_at')),
        proposal.label('proposal_name'),
        run_verify.label('run_verify'),
        boxes.label('boxes'),
    ).order_by(page.c.item_key)
    return statement


def _stored_box(element: Mapping[str, Any]) -> box_elements.RegionBox:
    values = dict(element)
    bbox = values.pop('bbox')
    return box_elements.RegionBox(bbox_norm=tuple(bbox), **values)


async def pending_region_items(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    limit: int,
    busy: Sequence[str] = (),
    parent_classes: Sequence[str] = (),
) -> list[PendingRegionItem]:
    """Up to ``limit`` items the region stage owes a pass, in key order (:func:`pending_region_statement`)."""
    rows = await session.execute(
        pending_region_statement(project_id, limit=limit, busy=busy, parent_classes=parent_classes)
    )
    return [
        PendingRegionItem(
            item_key=r.item_key,
            crop_id=to_wire(r.crop_id),
            image_id=to_wire(r.image_id),
            storage_key=make_key(*r.storage_key.split('/')),
            bbox=(r.bbox[0], r.bbox[1], r.bbox[2], r.bbox[3]),
            status=r.status,
            class_name=r.class_name,
            proposal_name=r.proposal_name,
            class_source=r.class_source,
            class_confidence=r.class_confidence,
            class_validated=r.class_validated,
            holdout=r.holdout,
            region_revision=r.region_revision,
            box_seq=r.box_seq,
            run_verify=r.run_verify,
            boxes=tuple(_stored_box(b) for b in r.boxes),
        )
        for r in rows
    ]


__all__ = [
    'IdPlan',
    'NewBox',
    'PendingRegionItem',
    'RegionItemResult',
    'RegionPrepared',
    'claimed_boxes',
    'current_statuses',
    'pending_region_items',
    'pending_region_statement',
    'plan_box_ids',
    'prepare_region_write',
]
