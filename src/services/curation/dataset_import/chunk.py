"""The per-image import flow and its chunk loop.

For each image: load it, plan the item labels against what the record already
holds on it, write the plan ahead to the ledger, then apply it: the import's
boxes and machine proposals as objects through the same ``index_items`` ingest
uses, then the labels, region boxes, provenance row and proposal notes on the
record (:mod:`~src.services.curation.dataset_import.record_write`). Every write
is idempotent, so a chunk the process died in is simply run again; the
write-ahead ledger row is what keeps ``created`` vs ``updated`` truthful across
that re-run.
"""

from __future__ import annotations

import asyncio
import dataclasses
from collections import defaultdict
from typing import TYPE_CHECKING, Any, Literal

from src.core.logging import get_logger
from src.services.curation.dataset_import import limits, reconcile, record_write
from src.services.curation.dataset_import.image_load import ImageLoadError, load_photo
from src.services.curation.dataset_import.image_plan import (
    ImagePlan,
    new_items,
    plan_image,
    split_boxes,
)
from src.services.curation.dataset_import.op_export_stems import (
    project_item_crop_boxes,
    resolve_stems,
)
from src.services.curation.dataset_import.record_write import RegionTarget
from src.services.curation.dataset_import.report import ImportReport
from src.services.curation.engine_detect import detect_file, frame_for_items, size_of_file
from src.services.curation.ingest_finish import PhotoJob
from src.services.curation.ingest_index import ImportOrigin
from src.services.curation.ingest_models import ERROR_KIND_DECODE_FAILED, IngestResult
from src.services.curation.ingest_stage import read_capture
from src.services.curation.proposal_merge import count_disagreements


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from src.domain.content_ref import ContentRef, PhotoFile
    from src.services.curation.dataset_import.context import ImportContext
    from src.services.curation.dataset_import.item_labels import ItemPlan
    from src.services.curation.dataset_import.scan import ScanEntry
    from src.services.curation.ingest_index import ImageContext
    from src.services.curation.item_doc import DetectedItem
    from src.services.curation.proposal_merge import MergePlan

logger = get_logger(__name__)


def _resolve_stem(ctx: ImportContext, entry: ScanEntry) -> ScanEntry:
    """An OpenProcessor-export entry whose stem names a doc this project
    already holds attaches to that doc's ORIGINAL image (the exported copy is
    resized, and coordinates are resize-invariant); an ``item_crop`` entry's
    boxes are first projected from the crop frame into the source frame."""
    res = ctx.stem_resolutions.get(entry.source_stem)
    if res is None:
        return entry
    boxes = project_item_crop_boxes(entry.boxes, res) if res.kind == 'item_crop' else entry.boxes
    return dataclasses.replace(entry, stored_key=res.storage_key, boxes=list(boxes))


@dataclasses.dataclass
class _Rejected:
    """An image that could not be imported: why, and whether it counts as failed or skipped."""

    outcome: Literal['failed', 'skipped']
    kind: str
    message: str = ''


@dataclasses.dataclass(frozen=True)
class _Photo:
    """An entry's file in the project and the name its images doc carries."""

    file: PhotoFile
    name: str


@dataclasses.dataclass
class _Loaded:
    """An entry's photo, identified and sized by the engine: ``detections`` are the project's
    detector boxes when the import runs one (the engine's detect call also sized the photo)."""

    img: ImageContext
    file: PhotoFile
    detections: list[DetectedItem]


async def _load(ctx: ImportContext, entry: ScanEntry) -> _Photo | _Rejected:
    try:
        return _Photo(*await load_photo(ctx, entry))
    except ImageLoadError as exc:
        return _Rejected('failed', exc.kind, str(exc))


async def _ingest_entry_image(
    ctx: ImportContext, entry: ScanEntry, photo: _Photo, stored: dict[str, Any] | None
) -> _Loaded | _Rejected:
    """Identify and size the entry's image; an unreadable image or a declared size that disagrees
    with the engine's rejects the entry. ``stored`` is the image already known to hold this
    content, when the caller has it."""
    file, name = photo.file, photo.name
    service = ctx.service
    identity = await service.identify(
        file.content,
        name,
        None,
        adopt_existing=True,
        known_existing=stored or _seen_copy(ctx, file.content),
    )
    if isinstance(identity, IngestResult):
        return _Rejected('failed', identity.error_kind or 'image_unreadable', identity.error or '')
    detections: list[DetectedItem] = []
    try:
        if ctx.uses_detector:
            found = await detect_file(service, file)
            detections = found.items
            width, height, route = found.width, found.height, found.decode_route
        else:
            size = await size_of_file(service, file, identity.image_id)
            width, height, route = size.width, size.height, size.decode_route
    except ValueError as exc:
        return _Rejected('failed', ERROR_KIND_DECODE_FAILED, str(exc))
    if entry.declared_size is not None and (width, height) != entry.declared_size:
        return _Rejected('skipped', 'image_size_mismatch')
    capture = None
    if identity.resolved.existing is None:
        job = PhotoJob(file, name, ctx.options.source_tag)
        got = await read_capture(job, new_photo=True)
        if isinstance(got, IngestResult):
            return _Rejected('failed', got.error_kind or 'image_unreadable', got.error or '')
        capture = got
    img = service.context_for(
        identity,
        file.content,
        name,
        ctx.options.source_tag,
        width=width,
        height=height,
        decode_route=route,
        capture=capture,
        ingest_run_id=ctx.import_id,
    )
    return _Loaded(img, file, detections)


async def _reject(
    ctx: ImportContext, base: dict[str, Any], rejected: _Rejected, report: ImportReport
) -> ImportReport:
    if rejected.outcome == 'skipped':
        return await _skipped(ctx, base, rejected.kind, report)
    return await _failed(ctx, base, rejected.kind, rejected.message, report)


def _pending_row(
    base: dict[str, Any], img: ImageContext, created_image: Any, plan: ImagePlan
) -> dict[str, Any]:
    """The write-ahead ledger row: what this image is about to do."""
    return {
        **base,
        'status': 'pending',
        'image_id': img.image_id,
        'image_path': img.image_path,
        'image_created': bool(created_image),
        'items': [
            {
                'crop_id': p.crop_id,
                'action': p.action,
            }
            for p in plan.plans
        ]
        + plan.dropped,
    }


def _tally_proposals(
    report: ImportReport, entry: ScanEntry, merge_plan: MergePlan, created: int
) -> None:
    report.proposals_merged += len(merge_plan.merged_into_locked)
    report.proposals_created += created
    for dis in merge_plan.disagreements:
        report.disagreement_samples.append({'rel_path': entry.rel_path, **dataclasses.asdict(dis)})
    for key, value in count_disagreements(merge_plan.disagreements).items():
        report.disagreement_counts[key] += value


def _tally_image(
    report: ImportReport,
    state: str,
    created_image: Any,
    frozen: frozenset[str],
) -> None:
    """The per-image report counters that do not depend on the apply results."""
    if state == 'negative':
        report.negatives += 1
    elif state == 'unlabeled':
        report.unlabeled += 1
    report.images_created += 1 if created_image else 0
    report.images_reused += 0 if created_image else 1
    report.holdout_frozen += len(frozen)


def _frozen_ids(
    ctx: ImportContext,
    entry: ScanEntry,
    plans: list[ItemPlan],
    object_ids: list[str],
) -> frozenset[str]:
    """The items the import holds out: the frame of a ``test`` split under a frozen split. The
    items it labels (created or updated; an item already held out is never written) and the
    objects it adds (standalone regions, region parents, machine proposals) are all held out."""
    if not (ctx.freeze_test and entry.split == 'test'):
        return frozenset()
    labelled = {p.crop_id for p in plans if p.action in ('created', 'updated')}
    return frozenset(labelled | set(object_ids))


async def _import_one(
    ctx: ImportContext,
    entry: ScanEntry,
    photo: _Photo | _Rejected,
    prior: dict[str, Any] | None,
    stored: dict[str, Any] | None = None,
) -> ImportReport:
    report = ImportReport()
    base: dict[str, Any] = {
        'source_stem': entry.source_stem,
        'rel_path': entry.rel_path,
        'split': entry.split,
        'label_state': entry.label_state,
        'froze_test': bool(ctx.freeze_test and entry.split == 'test'),
    }
    boxes = split_boxes(ctx, entry)
    state = entry.label_state
    if state == 'labeled' and not boxes.items and not boxes.regions:
        state = 'unlabeled'  # every box was skipped: says nothing about the frame

    if isinstance(photo, _Rejected):
        return await _reject(ctx, base, photo, report)
    loaded = await _ingest_entry_image(ctx, entry, photo, stored)
    if isinstance(loaded, _Rejected):
        return await _reject(ctx, base, loaded, report)
    img = loaded.img
    created_image = prior.get('image_created') if prior else img.created

    existing = await record_write.read_photo_items(img.image_id)
    plan = await plan_image(ctx, entry, boxes, state, img, prior, loaded.detections, existing)
    plans = plan.plans
    new = new_items(ctx, plan, img)
    parent_keys = {c.key for c in plan.parent_cands}
    try:
        img.gpu_frame = await frame_for_items(
            ctx.service,
            loaded.file,
            new.all(),
            width=img.width,
            height=img.height,
            image_id=img.image_id,
            whole_frame=img.created,
        )
    except ValueError as exc:
        return await _failed(ctx, base, ERROR_KIND_DECODE_FAILED, str(exc), report)

    row = _pending_row(base, img, created_image, plan)
    await ctx.ledger.write_ahead(base['rel_path'], row)

    # ---- apply
    outcome = await ctx.service.index_items(
        img, new.all(), import_origin=ImportOrigin(ctx.import_id)
    )
    if outcome.result.status == 'duplicate':
        return await _import_onto_stored(ctx, entry, photo, prior, img, base)
    if outcome.result.status == 'failed':
        return await _failed(
            ctx,
            base,
            outcome.result.error_kind or 'bulk_index',
            outcome.result.error or '',
            report,
        )
    ctx.seen_images[img.imohash] = {
        'image_id': img.image_id,
        'image_path': img.image_path,
        'sha256': img.content.sha256,
    }
    if outcome.result.crops_created and not img.created:
        ctx.added_to_existing.add(img.image_id)
    report.items_reconciled_removed += await reconcile.remove_dropped(ctx, plan.dropped)

    ledger_items = list(row['items'])
    cids = outcome.crop_ids
    n_labeled, n_standalone, n_parent = len(new.labeled), len(new.standalone), len(new.parents)
    standalone_ids = cids[n_labeled : n_labeled + n_standalone]
    parent_ids = cids[n_labeled + n_standalone : n_labeled + n_standalone + n_parent]
    machine_ids = cids[n_labeled + n_standalone + n_parent :]
    ledger_items.extend({'crop_id': cid, 'action': 'standalone'} for cid in standalone_ids)
    ledger_items.extend({'crop_id': cid, 'action': 'parent'} for cid in parent_ids)
    ledger_items.extend({'crop_id': cid, 'action': 'proposal'} for cid in machine_ids)

    frozen = _frozen_ids(ctx, entry, plans, [*standalone_ids, *parent_ids, *machine_ids])
    written = await record_write.write_image(
        ctx,
        entry,
        state,
        img.image_id,
        classes={p.crop_id: p.target for p in plans if p.action in ('created', 'updated')},
        regions=_region_targets(ctx, plan, state, parent_keys, standalone_ids),
        merge_plan=plan.merge_plan,
        frozen=frozen,
    )
    if plan.merge_plan is not None:
        _tally_proposals(report, entry, plan.merge_plan, len(machine_ids))
    updates = dict.fromkeys(written.conflicts, 'locked_conflict')
    ledger_boxes: list[dict[str, Any]] = []
    for cid, boxes_written in written.boxes.items():
        if cid not in standalone_ids:
            report.boxes_written += len(boxes_written)
        ledger_boxes.extend({'crop_id': cid, **b} for b in boxes_written)
    report.label_conflicts_locked += written.locked_regions

    _count_plans(report, plans, updates, n_labeled)
    report.parents_detected += n_parent
    report.standalone_regions += n_standalone
    _tally_image(report, state, created_image, frozen)

    final = {
        **row,
        'status': 'ok',
        'items': ledger_items,
        'boxes': ledger_boxes,
        'report': report.to_dict(),
    }
    await ctx.ledger.finish(base['rel_path'], final)
    return report


async def _import_onto_stored(
    ctx: ImportContext,
    entry: ScanEntry,
    photo: _Photo,
    prior: dict[str, Any] | None,
    img: ImageContext,
    base: dict[str, Any],
) -> ImportReport:
    """Another writer stored this content between the image's lookup and its
    write, so the images-doc create was refused and nothing was written (#358).
    Import the entry again onto that stored image, as a lookup that had seen it
    would have; the image is read by id, which does not wait for a refresh."""
    stored = await ctx.service.stored_image(img.image_id)
    if stored is None:
        message = f'images doc {img.image_id} was refused as existing but cannot be read'
        return await _failed(ctx, base, 'bulk_index', message, ImportReport())
    return await _import_one(ctx, entry, photo, prior, stored)


def _seen_copy(ctx: ImportContext, content: ContentRef) -> dict[str, Any] | None:
    """The image this import already stored with exactly this content, or None. ``imohash`` only
    picks the candidate; the SHA-256 recorded when that image was stored confirms it, so another
    file that shares the ``imohash`` is never taken for it."""
    seen = ctx.seen_images.get(content.imohash)
    if seen is None or seen.get('sha256') != content.sha256:
        return None
    return seen


def _count_plans(
    report: ImportReport, plans: list[ItemPlan], updates: dict[str, str], created: int
) -> None:
    report.items_created += created
    report.labels_written += created
    for plan in plans:
        if plan.action == 'locked_conflict' or updates.get(plan.crop_id) == 'locked_conflict':
            report.label_conflicts_locked += 1
        elif plan.action == 'updated':
            report.items_updated += 1
            report.labels_written += 1
        elif plan.action == 'noop':
            report.items_noop += 1


def _region_targets(
    ctx: ImportContext,
    plan: ImagePlan,
    state: str,
    parent_keys: set[str],
    standalone_ids: list[str],
) -> dict[str, RegionTarget]:
    """The items the dataset's region boxes are written on, by wire id: each parent the boxes
    attach to, each parent of a reviewed negative frame, and each standalone item."""
    negative_ok = bool(ctx.options.region_negatives and state in ('labeled', 'negative'))
    by_parent: dict[str, list[Any]] = {}
    for a in plan.attach.attachments:
        by_parent.setdefault(a.parent_key, []).append(a.box)
    targets = {key: RegionTarget(boxes, negative_ok) for key, boxes in by_parent.items()}
    if negative_ok:
        for key in sorted(parent_keys):
            targets.setdefault(key, RegionTarget([], negative=True))
    for cid in standalone_ids:
        targets[cid] = RegionTarget([], standalone=True)
    return targets


async def _failed(
    ctx: ImportContext,
    base: dict[str, Any],
    kind: str,
    message: str,
    report: ImportReport,
) -> ImportReport:
    report.images_failed += 1
    await ctx.ledger.finish(
        base['rel_path'],
        {
            **base,
            'status': 'failed',
            'error_kind': kind,
            'error': message[:300],
            'report': report.to_dict(),
        },
    )
    return report


async def _skipped(
    ctx: ImportContext, base: dict[str, Any], kind: str, report: ImportReport
) -> ImportReport:
    report.images_skipped += 1
    await ctx.ledger.finish(
        base['rel_path'],
        {**base, 'status': 'skipped', 'error_kind': kind, 'report': report.to_dict()},
    )
    return report


async def import_chunk(
    ctx: ImportContext,
    entries: list[ScanEntry],
    priors: dict[str, dict[str, Any] | None],
    *,
    after_image: Callable[[ImportReport, int], Awaitable[None]] | None = None,
    done: dict[str, ImportReport] | None = None,
) -> ImportReport:
    """Import one chunk of claimed images, :data:`~.limits.IMPORT_CONCURRENCY` at a time; returns its
    report. ``priors`` maps an image's ``rel_path`` to the write-ahead row an earlier attempt left on it;
    ``after_image`` is awaited after each image with the chunk's report so far and how many of its images
    are done. ``done`` collects the finished images' reports: the same dict given to a second call for
    the chunk (the first met a model still loading) leaves those images alone.

    Entries with the same content follow each other in scan order: the later one plans on the items
    the earlier one stored. An error starts no further image and is raised once the images under way
    have ended, so none stops between its write-ahead row and its result."""
    reports = {} if done is None else done
    total = ImportReport()
    for report in reports.values():
        total.add(report)
    if ctx.source_format == 'openprocessor_export':
        ctx.stem_resolutions = await resolve_stems(entries)
    if not reports:
        ctx.added_to_existing.clear()
    slots = asyncio.Semaphore(limits.IMPORT_CONCURRENCY)
    # asyncio.Lock wakes its waiters first come, first served, so the images reach the lock of their
    # content in scan order (https://docs.python.org/3/library/asyncio-sync.html#asyncio.Lock)
    loading, showing = asyncio.Lock(), asyncio.Lock()
    same_content: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
    failed = asyncio.Event()

    async def run(entry: ScanEntry) -> None:
        async with slots:
            if failed.is_set():
                return
            try:
                async with loading:
                    resolved = _resolve_stem(ctx, entry)
                    photo = await _load(ctx, resolved)
                key = photo.file.content.sha256 if isinstance(photo, _Photo) else entry.rel_path
                async with same_content[key]:
                    report = await _import_one(ctx, resolved, photo, priors.get(entry.rel_path))
                async with showing:
                    reports[entry.rel_path] = report
                    total.add(report)
                    if after_image is not None:
                        await after_image(total, len(reports))
            except BaseException:
                failed.set()
                raise

    waiting = [run(entry) for entry in entries if entry.rel_path not in reports]
    for ended in await asyncio.gather(*waiting, return_exceptions=True):
        if ended is not None:
            raise ended
    # summed again in scan order: the samples a report keeps do not depend on which image was quicker
    total = ImportReport()
    for entry in entries:
        total.add(reports[entry.rel_path])
    if ctx.enqueue_pending is not None and ctx.added_to_existing:
        await ctx.enqueue_pending(sorted(ctx.added_to_existing))
    return total


__all__ = ['import_chunk']
