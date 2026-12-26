"""The page transaction of a combine: one source page into the target, on the record (3b, D9).

:func:`copy_page` reads what the target holds of the page's photos (a short transaction), puts the
files of the new photos in place (no database), then writes the page in ONE target transaction in
the lock order of 15a section 7: the imohash locks and the photos (:func:`store_new_photos`), the
photo locks, the existing items of duplicate photos (seen for the merge rules), ``attach`` of the
objects with detections, the items with none, the copied counters, then the claims in chunks of
:data:`~src.services.record.human.CHUNK` items through ``apply``, and the rows that hang off them
(notes, provenance, vectors, ledger, near-duplicate marks, events). A person's decision travels as
a claim of the combine actor (:mod:`src.domain.claim_builders_combine`); machine results travel as
rows. A page redone after a lost checkpoint writes nothing twice: a photo this source already
wrote is found by its provenance row, and the claims' unique key (operation, kind, subject) holds
for the rest. A photo another job stored first is planned again, and is then one the target
holds. The plan is made by the pure modules of this package; nothing here decides what a merge is.
"""

from __future__ import annotations

import uuid
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from src.config.project_context import ProjectHasNoKeyError
from src.core.logging import get_logger
from src.db.params import chunked
from src.db.repos import combine_reads, combine_writes
from src.db.repos.analysers import LedgerEntry, get_or_create_analyser, record_ledger
from src.db.repos.fold_load import load_registry
from src.db.repos.item_notes import NewNote, add_import_notes
from src.db.repos.items import NewItem, insert_items, item_keys_by_crop_id, item_keys_of_photos
from src.db.repos.photo_locks import lock_photos
from src.db.repos.photo_provenance import NewProvenance, combined_origins, insert_provenance
from src.db.repos.photos import NewPhoto, photo_keys_by_image_id, photos_by_sha256
from src.db.repos.results import ResultWrite
from src.db.session import async_session_factory, project_tx
from src.domain.claim_builders_combine import (
    carried_photo_values,
    carry_item_claims,
    combine_holdout_freeze,
)
from src.domain.fold_class import freeze_machine_class
from src.domain.item_geometry import crop_revision
from src.services.curation.ingest_index import store_new_photos
from src.services.events.publish import apublish_crops_created
from src.services.near_duplicates.pending import enqueue_pending
from src.services.projects.combine import (
    item_copy,
    merge_copy,
    page_plan,
    region_copy,
    region_seed,
    source_hold,
    vector_copy,
)
from src.services.projects.combine.source import LEFT_OUT_BY_RULES
from src.services.projects.combine.storage import place_files, target_key
from src.services.record.apply import apply
from src.services.record.attach import FoundObject, attach
from src.services.record.context import fold_context
from src.services.record.human import CHUNK, lock_scope, see_items


if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.config.projects import ProjectRecord
    from src.db.repos.embedding_spaces import SpaceRow
    from src.domain.claims import ClaimDraft
    from src.domain.embedding_spaces import Target
    from src.domain.results import RegistrySnapshot
    from src.services.projects.combine.dedup import MergeDecision
    from src.services.projects.combine.mapping import CombineMapping
    from src.services.projects.combine.models import HoldoutMode
    from src.services.projects.combine.selection import KeepPhotos
    from src.services.projects.combine.source import SourceItem, SourcePage, SourcePhoto
    from src.services.record.apply import FoldContext
    from src.services.record.human import Seen

logger = get_logger(__name__)

OPERATION_KIND = 'combine'
PROPOSED_ANALYSER_NAME = region_copy.COMBINE_DETECTOR


def source_op_id(job_id: uuid.UUID, index: int) -> uuid.UUID:
    """The id of the label operation of one source of a job (D8; Python ``uuid.uuid5``)."""
    return uuid.uuid5(job_id, f'source:{index}')


async def proposed_analyser_id(session: AsyncSession, job_id: uuid.UUID) -> int:
    """The analyser of the proposed boxes a job brings for region-class items (D-Q5); an existing
    analyser kind (``import``), so no CHECK changes."""
    return await get_or_create_analyser(
        session,
        kind='import',
        name=PROPOSED_ANALYSER_NAME,
        version=str(job_id),
        params={'job_id': str(job_id)},
    )


@dataclass(frozen=True)
class PageContext:
    """What every page of a job shares, read once (the target is ``building``: nobody else changes
    it)."""

    target: ProjectRecord
    job_id: uuid.UUID
    sources: tuple[ProjectRecord, ...]
    """In list order: the first wins a conflict and is the copy a duplicate merges into."""
    op_ids: tuple[uuid.UUID, ...]
    """:func:`source_op_id` of each source."""
    mapping: CombineMapping
    target_ids: Mapping[str, int]
    """The target's class id of each class name."""
    source_registries: Mapping[str, RegistrySnapshot]
    """Each source's registry by slug: what its stored class names mean now."""
    vector_plan: Mapping[Target, SpaceRow | None]
    location_policy: str
    proposed_analyser: int
    dedup_iou: float
    holdout: HoldoutMode
    texts_admitted: bool
    """Whether the target may store readings of plate text (its mode, read once per job)."""
    region_parents: tuple[str, ...] | None
    """:func:`~.region_seed.region_parents` of the target, read once per job."""
    containment: float = region_copy.DEFAULT_CONTAINMENT
    keep: KeepPhotos | None = None
    """``SendSelection.keep``: asked again when a page is written."""


@dataclass(frozen=True)
class PageResult:
    counts: Counter[str]
    claims: int
    """Claims appended now: zero for a page already written."""


@dataclass
class _Copy:
    """A source item that becomes an item of the target."""

    item: SourceItem
    photo: SourcePhoto
    tkey: int
    """The target photo key."""


@dataclass
class _Work:
    """What one target photo's apply writes."""

    claims: list[ClaimDraft] = field(default_factory=list)
    results: list[ResultWrite] = field(default_factory=list)
    keys: set[int] = field(default_factory=set)


@dataclass(frozen=True)
class _Seen:
    """What the target holds of the page's photos before the write."""

    plan: page_plan.PagePlan
    combined: Mapping[tuple[int, str, str], uuid.UUID | None]


def _ids(target: ProjectRecord) -> tuple[uuid.UUID, int]:
    if target.id is None or target.lock_key is None:
        msg = f"project '{target.slug}' has no database identity or lock_key"
        raise ProjectHasNoKeyError(msg)
    return target.id, target.lock_key


async def _read_plan(ctx: PageContext, index: int, page: SourcePage) -> _Seen:
    """R5 and :func:`~page_plan.split_page`: which photos are new, duplicate, replayed or refused."""
    tid, _ = _ids(ctx.target)
    shas = [p.content_sha256 for p in page.photos]
    async with async_session_factory()() as session, project_tx(session, tid):
        held = await photos_by_sha256(session, tid, shas)
        combined = await combined_origins(session, tid, [k for k, _ in held.values()])
        fresh = [p for p in page.photos if p.content_sha256 not in held]
        taken = await photo_keys_by_image_id(session, tid, [p.image_id for p in fresh])
        retried = [page_plan.taken_content_id(p) for p in fresh if p.image_id in taken]
        taken |= await photo_keys_by_image_id(session, tid, retried)
    plan = page_plan.split_page(
        page.photos,
        held=held,
        combined=combined,
        taken_ids=set(taken),
        source_slug=ctx.sources[index].slug,
        earlier_sources=[s.slug for s in ctx.sources[:index]],
        other_jobs={row for row, job in combined.items() if job != ctx.job_id},
    )
    return _Seen(plan, combined)


class _StoredMeanwhileError(Exception):
    """Another transaction stored photos of the page between its plan and its write."""

    def __init__(self, held: Collection[str]) -> None:
        super().__init__(f'{len(held)} photos of the page are in the target now')
        self.held = held
        """The image ids whose exact bytes the target holds."""


async def copy_page(ctx: PageContext, index: int, page: SourcePage) -> PageResult:
    """Copy (or merge) one source page into the target; the page's report counters. A photo that
    another job stored after the page was planned (two parts of a send may overlap) is planned again:
    the page is read once more, and the photo is then one the target holds."""
    while True:
        try:
            return await _copy_planned(ctx, index, page)
        except _StoredMeanwhileError as exc:
            logger.info('combine_page_planned_again', job_id=str(ctx.job_id), reason=str(exc))


async def _copy_planned(ctx: PageContext, index: int, page: SourcePage) -> PageResult:
    seen = await _read_plan(ctx, index, page)
    source = ctx.sources[index]
    keys = [
        target_key(p.storage_key, source_slug=source.slug, target=ctx.target) for p in seen.plan.new
    ]
    placed, files = await place_files(ctx.target, keys)
    tid, _ = _ids(ctx.target)

    async def unplace(session: AsyncSession, photos: Iterable[SourcePhoto]) -> None:
        shas = {p.storage_key: p.content_sha256.hex() for p in photos}
        await source_hold.unplace(session, ctx.target, shas, keys, placed)

    plan, left_out = seen.plan, 0
    try:
        while True:
            async with async_session_factory()() as session, project_tx(session, tid):
                plan, gone, dropped = await source_hold.hold_sources(
                    session, source, plan, keep=ctx.keep
                )
                left_out += dropped
                if gone:  # removed and committed before the write, holding only the hash locks
                    await unplace(session, gone)
                    continue
                writer = _Writer(session, ctx, index, page, replace(seen, plan=plan), placed)
                result = await writer.run()
            break
    except _StoredMeanwhileError as exc:
        async with async_session_factory()() as session, project_tx(session, tid):
            await unplace(session, [p for p in seen.plan.new if p.image_id in exc.held])
        raise
    if left_out:
        result.counts[LEFT_OUT_BY_RULES] += left_out
    result.counts.update(files)
    return result


def _new_photo(photo: SourcePhoto, placed: Mapping[str, str], job_id: uuid.UUID) -> NewPhoto:
    return NewPhoto(
        image_id=photo.image_id,
        imohash=photo.imohash,
        content_sha256=photo.content_sha256,
        storage_key=placed[photo.storage_key],
        size_bytes=photo.size_bytes,
        width=photo.width,
        height=photo.height,
        frame=photo.frame,
        decode_route=photo.decode_route,
        source=photo.source,
        source_identifier=photo.source_identifier,
        ingest_run_tag=str(job_id),
        source_state=photo.source_state,
        client_metadata=photo.client_metadata,
    )


class _Writer:
    """One page's target transaction, phase by phase."""

    def __init__(
        self,
        session: AsyncSession,
        ctx: PageContext,
        index: int,
        page: SourcePage,
        seen: _Seen,
        placed: Mapping[str, str],
    ) -> None:
        self.session = session
        self.ctx = ctx
        self.page = page
        self.slug = ctx.sources[index].slug
        self.op = ctx.op_ids[index]
        self.tid, self.lock_key = _ids(ctx.target)
        self.plan = seen.plan
        self.combined = seen.combined
        self.placed = placed
        # a photo that took the SHA-256 id carries re-derived crop ids: its items are in the plan, not in the page
        planned = [*page.photos, *seen.plan.new, *(m.photo for m in seen.plan.replayed)]
        self.actions = page_plan.item_actions(planned, ctx.mapping, self.slug)
        self.rename = item_copy.renamer(
            ctx.mapping.per_source.get(self.slug, {}),
            ctx.target_ids,
            ctx.source_registries[self.slug],
        )
        self.tkeys: dict[int, int] = {}
        self.held: dict[int, list[Seen]] = {}
        self.merges: dict[str, MergeDecision] = {}
        self.copies: list[_Copy] = []
        self.keys: dict[str, int] = {}
        self.work: dict[int, _Work] = {}
        self.counts: Counter[str] = Counter()
        self.claims = 0
        self.captured: dict[int, item_copy.Row] = {}
        self.standalone: list[tuple[str, str]] = []
        """``(crop id, image id)`` of the standalone region items made."""
        self.context: FoldContext

    # ---------------------------------------------------------------- phases

    async def run(self) -> PageResult:
        self.context = await fold_context(self.session, self.tid)
        await self._store_photos()
        await self._merge_decisions()
        self.counts.update(page_plan.counts_of(self.plan, self.actions, self.merges))
        await self._attach()
        await self._claims()
        await self._holdout_pass()
        await region_seed.seed_copied(
            self.session,
            self.tid,
            {self.keys[c.item.keys.crop_id]: c.item for c in self.copies},
            parents=self.ctx.region_parents,
            context=self.context,
        )
        await self._rows()
        return PageResult(self.counts, self.claims)

    async def _store_photos(self) -> None:
        rows = [_new_photo(p, self.placed, self.ctx.job_id) for p in self.plan.new]
        answer = await store_new_photos(self.session, self.tid, self.lock_key, rows)
        if answer.duplicate or answer.taken or answer.raced:
            raise _StoredMeanwhileError(answer.duplicate.keys())
        stored = tuple(p for p in self.plan.new if p.image_id in answer.stored)
        lost = tuple(p for p in self.plan.new if p.image_id not in answer.stored)
        self.plan = replace(self.plan, new=stored, failed=(*self.plan.failed, *lost))
        for photo in stored:
            self.tkeys[photo.photo_key] = answer.stored[photo.image_id]
        for match in (*self.plan.duplicate, *self.plan.replayed):
            self.tkeys[match.photo.photo_key] = match.target_key

    def _written_matches(self) -> list[page_plan.Matched]:
        return list(self.plan.duplicate)

    def _merged_matches(self) -> list[page_plan.Matched]:
        """Duplicate photos, written now or (replayed) only counted."""
        replayed = [m for m in self.plan.replayed if not m.copied_here]
        return [*self.plan.duplicate, *replayed]

    async def _merge_decisions(self) -> None:
        fresh = [self.tkeys[p.photo_key] for p in self.plan.new]
        written = self._written_matches()
        await lock_photos(self.session, [*fresh, *(m.target_key for m in written)])
        matches = self._merged_matches()
        keys = await item_keys_of_photos(self.session, [m.target_key for m in matches])
        if written:
            await lock_scope(
                self.session,
                await item_keys_of_photos(self.session, [m.target_key for m in written]),
                ranked=True,
            )
        existing = await see_items(self.session, self.tid, keys, context=self.context)
        for seen in existing.values():
            self.held.setdefault(seen.state.photo_key, []).append(seen)
        replayed = {m.photo.photo_key for m in self.plan.replayed}
        for match in matches:
            self.merges.update(
                merge_copy.decide(
                    match.photo.items,
                    self.held.get(match.target_key, []),
                    self.actions,
                    iou_min=self.ctx.dedup_iou,
                    replayed=match.photo.photo_key in replayed,
                )
            )

    @property
    def _carries_freezes(self) -> bool:
        """An item held out in a source is held out in the target."""
        return self.ctx.holdout == 'preserve_union'

    async def _attach(self) -> None:
        for photo in self.plan.new:
            self._take(photo, self.tkeys[photo.photo_key], union_only=False)
        for match in self._written_matches():
            self._take(match.photo, match.target_key, union_only=True)
        found: dict[int, list[FoundObject]] = {}
        for copy in self.copies:
            made = item_copy.found_object(
                copy.item,
                self.rename,
                self.op,
                texts=self.ctx.texts_admitted,
                freeze=self._carries_freezes,
            )
            if made is not None:
                found.setdefault(copy.tkey, []).append(made)
        fresh = [self.tkeys[p.photo_key] for p in self.plan.new]
        photos = sorted({*fresh, *found})
        derivatives = [
            item_copy.derivatives_of(r, photo_key=self.tkeys[p.photo_key]).rows[0]
            for p in self.plan.new
            for r in p.rows.get('photo_derivatives', ())
        ]
        capture = [
            item_copy.capture_of(
                # a row made for what a person set names the job's analyser
                {**r, 'analyser_id': r['analyser_id'] or self.ctx.proposed_analyser},
                self.ctx.location_policy,
                photo_key=self.tkeys[p.photo_key],
            )
            for p in self.plan.new
            for r in p.rows.get('photo_capture', ())
        ]
        self.captured = {r['photo_key']: r for r in capture}
        if photos:
            await attach(
                self.session,
                self.tid,
                photos,
                found,
                self.context,
                lock_key=self.lock_key,
                results=[ResultWrite('photo_derivatives', derivatives)] if derivatives else [],
                capture=capture,
            )
        loose = [NewItem(c.tkey, c.item.keys.crop_id) for c in self.copies]
        await insert_items(self.session, self.tid, loose)
        self.keys = await item_keys_by_crop_id(
            self.session, self.tid, [c.item.keys.crop_id for c in self.copies]
        )
        await combine_writes.copy_item_counters(
            self.session,
            [
                (
                    self.keys[c.item.keys.crop_id],
                    c.item.keys.box_seq,
                    c.item.keys.geometry_seq,
                    c.item.keys.region_seq,
                )
                for c in self.copies
            ],
        )

    def _take(self, photo: SourcePhoto, tkey: int, *, union_only: bool) -> None:
        """The photo's items that become target items: every ``copy`` item of a new photo, the
        ``union`` ones of a duplicate."""
        for item in photo.items:
            crop = item.keys.crop_id
            if self.actions[crop].kind != 'copy':
                continue
            if union_only and self.merges[crop].kind != 'union':
                continue
            self.copies.append(_Copy(item, photo, tkey))

    def _work(self, tkey: int) -> _Work:
        return self.work.setdefault(tkey, _Work())

    async def _claims(self) -> None:
        """Every claim and result row of the page, then ``apply`` per photo group."""
        for copy in self.copies:
            self._carry(copy)
        self._carry_photo_values()
        self._merge_writes()
        await self._regions()
        await self._apply_groups()

    def _carry(self, copy: _Copy) -> None:
        item, work = copy.item, self._work(copy.tkey)
        key = self.keys[item.keys.crop_id]
        work.keys.add(key)
        work.claims += carry_item_claims(
            item.claims,
            job_id=str(self.ctx.job_id),
            source_slug=self.slug,
            op_id=str(self.op),
            photo_key=copy.tkey,
            rename=self.rename,
            borrow_hint=item_copy.hint_borrower(item, self.ctx.source_registries[self.slug]),
            class_claim_id=item.state.class_claim_id,
            freeze=self._carries_freezes,
            class_name=item.class_name,
            class_id=item.state.class_id,
            label_source=item.state.label_source,
        )
        if item_copy.chosen_detection(item) is None:
            for table, rows in item_copy.item_results(
                item,
                self.rename,
                self.op,
                chosen=None,
                texts=self.ctx.texts_admitted,
                freeze=self._carries_freezes,
            ).items():
                work.results.append(ResultWrite(table, [{**r, 'item_key': key} for r in rows]))

    def _carry_photo_values(self) -> None:
        """What a person set on a new photo becomes their claim in the target too: a later read of
        the file then leaves it alone."""
        for photo in self.plan.new:
            tkey = self.tkeys[photo.photo_key]
            if photo.person_set and tkey in self.captured:
                self._work(tkey).claims += carried_photo_values(
                    tkey,
                    self.captured[tkey],
                    photo.person_set,
                    job_id=str(self.ctx.job_id),
                    source_slug=self.slug,
                    op_id=str(self.op),
                )

    def _first_source(self, tkey: int) -> str:
        """The earliest listed source that wrote the target photo (D16: a held item is named for
        it)."""
        order = {s.slug: n for n, s in enumerate(self.ctx.sources)}
        slugs = [slug for k, slug, _ in self.combined if k == tkey]
        return min(slugs, key=lambda s: order.get(s, len(order))) if slugs else self.slug

    def _merge_writes(self) -> None:
        for match in self.plan.duplicate:
            for item in match.photo.items:
                decision = self.merges.get(item.keys.crop_id)
                if decision is None or decision.kind == 'union' or decision.existing is None:
                    continue
                held = self.held[match.target_key][decision.existing]
                origin = merge_copy.origin_of(
                    self._first_source(match.target_key), held.view.crop_id
                )
                written = merge_copy.merge_writes(
                    item,
                    decision,
                    held,
                    job_id=self.ctx.job_id,
                    source_slug=self.slug,
                    held_origin=origin,
                    op_id=self.op,
                    rename=self.rename,
                    borrow_hint=item_copy.hint_borrower(
                        item, self.ctx.source_registries[self.slug]
                    ),
                    freeze=self._carries_freezes,
                )
                work = self._work(match.target_key)
                work.claims += written.claims
                work.results += written.results
                work.keys.add(held.key)
            self._work(match.target_key).keys.update(
                s.key for s in self.held.get(match.target_key, ())
            )

    async def _regions(self) -> None:
        """Place the region-class items of the page's written photos (:mod:`.region_copy`)."""
        wanted: dict[int, tuple[SourcePhoto, list[SourceItem]]] = {}
        for photo in self.plan.new:
            self._wanted(wanted, photo, self.tkeys[photo.photo_key])
        for match in self._written_matches():
            self._wanted(wanted, match.photo, match.target_key)
        if not wanted:
            return
        keys = await item_keys_of_photos(self.session, wanted)
        seen = await see_items(self.session, self.tid, keys, context=self.context)
        by_crop = {c.item.keys.crop_id: c.item for c in self.copies}
        reserved = self._reserved()
        ctx = region_copy.RegionContext(
            job_id=str(self.ctx.job_id),
            source_slug=self.slug,
            op_id=str(self.op),
            analyser_id=self.ctx.proposed_analyser,
            containment=self.ctx.containment,
        )
        for tkey, (photo, items) in wanted.items():
            parents = [
                region_copy.parent_of_seen(
                    s,
                    source=by_crop.get(s.view.crop_id),
                    reserved=reserved.get(s.view.crop_id, ()),
                )
                for s in seen.values()
                if s.state.photo_key == tkey
            ]
            planned = region_copy.place_regions(
                items,
                parents,
                photo_key=tkey,
                frame=photo.frame,
                image_id=photo.image_id,
                ctx=ctx,
            )
            self.counts.update(planned.counts)
            await self._place(
                tkey, photo.image_id, planned, {s.view.crop_id: s.key for s in seen.values()}
            )

    def _wanted(
        self,
        wanted: dict[int, tuple[SourcePhoto, list[SourceItem]]],
        photo: SourcePhoto,
        tkey: int,
    ) -> None:
        items = [i for i in photo.items if self.actions[i.keys.crop_id].kind == 'region']
        if items:
            wanted[tkey] = (photo, items)

    def _reserved(self) -> dict[str, tuple[str, ...]]:
        """The box ids the carried claims of each copied item name."""
        out: dict[str, set[str]] = {}
        for copy in self.copies:
            for draft in self._work(copy.tkey).claims:
                if draft.subject.crop_id == copy.item.keys.crop_id and draft.subject.box_id:
                    out.setdefault(draft.subject.crop_id, set()).add(draft.subject.box_id)
        return {crop: tuple(sorted(ids)) for crop, ids in out.items()}

    async def _place(
        self, tkey: int, image_id: str, planned: region_copy.RegionPlan, keys: Mapping[str, int]
    ) -> None:
        work = self._work(tkey)
        stored = await insert_items(
            self.session, self.tid, [NewItem(tkey, s.view.crop_id) for s in planned.standalone]
        )
        known = {**keys, **stored}
        self.standalone += [(crop, image_id) for crop in stored]
        for crop, drafts in planned.claims.items():
            work.claims += drafts
            work.keys.add(known[crop])
        for crop, rows in planned.rows.items():
            work.results.append(
                ResultWrite('region_boxes', [{**r, 'item_key': known[crop]} for r in rows])
            )
            work.keys.add(known[crop])

    async def _apply_groups(self) -> None:
        """``apply`` per group of photos of at most :data:`CHUNK` items (a photo never splits)."""
        group: list[int] = []
        size = 0
        for tkey in sorted(self.work):
            work = self.work[tkey]
            if not work.claims and not work.results:
                continue
            if group and size + len(work.keys) > CHUNK:
                await self._apply(group)
                group, size = [], 0
            group.append(tkey)
            size += len(work.keys)
        if group:
            await self._apply(group)

    async def _apply(self, tkeys: Sequence[int]) -> None:
        works = [self.work[k] for k in tkeys]
        outcome = await apply(
            self.session,
            self.tid,
            claims=[c for w in works for c in w.claims],
            results=[r for w in works for r in w.results],
            item_keys=sorted({k for w in works for k in w.keys}),
            context=self.context,
            photo_scope=True,
        )
        self.claims += len(outcome.appended)

    async def _holdout_pass(self) -> None:
        """The items of a ``test`` photo that no carried freeze holds out yet (D11), frozen under
        this source's operation from the target fold."""
        if self.ctx.holdout != 'preserve_union':
            return
        tkeys = [self.tkeys[p.photo_key] for p in self.plan.new if p.split == 'test']
        tkeys += [m.target_key for m in self._written_matches() if m.photo.split == 'test']
        keys = await item_keys_of_photos(self.session, tkeys)
        if not keys:
            return
        registry = await load_registry(self.session, self.tid)
        for chunk in chunked(sorted(set(keys)), 1, cap=CHUNK):
            seen = await see_items(self.session, self.tid, chunk, context=self.context)
            drafts = [
                d
                for s in seen.values()
                if not s.state.holdout
                for d in combine_holdout_freeze(
                    s.view,
                    job_id=str(self.ctx.job_id),
                    machine_class=freeze_machine_class(s.inputs, registry, self.context.settings),
                    op_id=str(self.op),
                )
            ]
            if drafts:
                outcome = await apply(
                    self.session,
                    self.tid,
                    claims=drafts,
                    item_keys=chunk,
                    context=self.context,
                )
                self.claims += len(outcome.appended)

    # ----------------------------------------------------------- side rows

    async def _rows(self) -> None:
        await self._notes()
        await self._provenance()
        selection = await self._vectors()
        await self._ledger(selection.copied_spaces)
        await self._marks()

    async def _notes(self) -> None:
        notes = [
            NewNote(self.keys[c.item.keys.crop_id], n.kind, n.analyser_id, None, n.body)
            for c in self.copies
            for n in item_copy.notes_of(c.item)
        ]
        await add_import_notes(self.session, self.tid, notes)

    async def _provenance(self) -> None:
        names = self.ctx.mapping.target_classes
        per_source = self.ctx.mapping.per_source.get(self.slug, {})
        registry = self.ctx.source_registries[self.slug]
        photos = [(p, self.tkeys[p.photo_key]) for p in self.plan.new]
        photos += [(m.photo, m.target_key) for m in self._written_matches()]
        rows = [
            NewProvenance(
                photo_key=tkey,
                kind='combine',
                combine_job_id=self.ctx.job_id,
                dataset_split=p.split,
                label_state='negative' if p.negative else None,
                negative_for=tuple(
                    item_copy.map_negative_for(p.negative_for, per_source, names, registry)
                )
                if p.negative
                else (),
                origin_project_slug=self.slug,
                origin_image_id=self.plan.origins.get(p.image_id, p.image_id),
            )
            for p, tkey in photos
        ]
        await insert_provenance(self.session, self.tid, rows)

    async def _vectors(self) -> vector_copy.Selection:
        items = [
            vector_copy.ItemSubject(
                c.item.keys.item_key,
                self.keys[c.item.keys.crop_id],
                crop_revision(c.item.state.bbox),
                c.item.state.region_revision,
            )
            for c in self.copies
        ]
        photos = [
            vector_copy.PhotoSubject(p.photo_key, self.tkeys[p.photo_key]) for p in self.plan.new
        ]
        boxes = [
            vector_copy.BoxSubject(
                r['box_key'],
                self.keys[c.item.keys.crop_id],
                r['box_id'],
                r['state'],
                c.item.state.region_revision,
            )
            for c in self.copies
            for r in c.item.results.get('region_boxes', ())
        ]
        picked = vector_copy.select_vectors(
            self.ctx.vector_plan, self.page.vectors, items=items, photos=photos, boxes=boxes
        )
        revisions = await combine_reads.target_revisions(self.session, list(self.keys.values()))
        self.counts['embeddings_dropped'] += await vector_copy.copy_vectors(
            self.session, self.tid, self.lock_key, self.ctx.vector_plan, picked, revisions
        )
        return picked

    async def _ledger(self, spaces: set[str]) -> None:
        entries: list[LedgerEntry] = []
        for photo in self.plan.new:
            entries += item_copy.ledger_of(
                photo.rows.get('analysis_ledger', ()),
                photo_key=self.tkeys[photo.photo_key],
                copied_spaces=spaces,
            )
        await record_ledger(self.session, self.tid, entries)

    async def _marks(self) -> None:
        """The near-duplicate ``added`` marks and the ``crop.created`` events, as ingest writes
        them."""
        created = [(c.item.keys.crop_id, c.photo.image_id) for c in self.copies] + self.standalone
        images = [p.image_id for p in self.plan.new]
        if created:
            await enqueue_pending(self.session, self.tid, 'item', [c for c, _ in created], 'added')
            await apublish_crops_created(created, session=self.session)
        if images:
            await enqueue_pending(self.session, self.tid, 'image', images, 'added')


__all__ = [
    'OPERATION_KIND',
    'PageContext',
    'PageResult',
    'copy_page',
    'proposed_analyser_id',
    'source_op_id',
]
