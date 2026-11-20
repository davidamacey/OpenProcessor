"""The per-image import flow and its chunk loop.

For each image: load it, plan the item labels against what the image
already holds, write the plan ahead to the ledger, then apply it: item
labels through the single class-label writer, new items through the same
``index_items`` ingest uses, region boxes, the negative-frame state, and
(``propose``) machine proposals. Every write is idempotent, so a chunk the
process died in is simply run again; the write-ahead ledger row is what
keeps ``created`` vs ``updated`` truthful across that re-run.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from src.clients.occ import occ_update_one
from src.core.logging import get_logger
from src.domain.nested_limit import ERROR_CODE, NestedLimitError
from src.services.curation.dataset_import import reconcile, region_labels
from src.services.curation.dataset_import.image_load import ImageLoadError, load_photo
from src.services.curation.dataset_import.image_plan import (
    ImagePlan,
    NewItems,
    new_items,
    plan_image,
    split_boxes,
)
from src.services.curation.dataset_import.item_labels import (
    ItemPlan,
    apply_item_updates,
    stamp_matched_noops,
)
from src.services.curation.dataset_import.op_export_stems import (
    project_item_crop_boxes,
    resolve_stems,
)
from src.services.curation.dataset_import.proposals import note_matches
from src.services.curation.dataset_import.report import ImportReport
from src.services.curation.engine_detect import detect_file, frame_for_items, size_of_file
from src.services.curation.ingest_finish import PhotoJob
from src.services.curation.ingest_models import ERROR_KIND_DECODE_FAILED, IngestResult
from src.services.curation.ingest_stage import read_capture
from src.services.curation.proposal_merge import count_disagreements
from src.services.embedding_spaces.readers import vector_source_excludes
from src.services.rejections import rejection
from src.utils.timeutil import now_iso


if TYPE_CHECKING:
    from src.domain.content_ref import ContentRef, PhotoFile
    from src.services.curation.dataset_import.context import ImportContext
    from src.services.curation.dataset_import.scan import LabelBox, ScanEntry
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
    return dataclasses.replace(entry, abs_image_path=Path(res.image_path), boxes=list(boxes))


def _image_stamp(
    ctx: ImportContext, entry: ScanEntry, state: str, current: dict[str, Any]
) -> dict[str, Any]:
    ids = list(current.get('import_ids') or [])
    if ctx.import_id not in ids:
        ids.append(ctx.import_id)
    stamp: dict[str, Any] = {
        'import_ids': ids,
        'import_source_stem': entry.source_stem,
        'import_label_state': state,
    }
    if state == 'negative':
        stamp['negative_for'] = ctx.negative_for
    if entry.split:
        stamp['dataset_split'] = entry.split
    if entry.stratum:
        stamp['import_stratum'] = entry.stratum
    if entry.hard_negative:
        stamp['import_hard_negative'] = True
    return stamp


async def _stamp_existing_image(
    ctx: ImportContext, image_id: str, entry: ScanEntry, state: str
) -> None:
    def merger(current: dict[str, Any]) -> dict[str, Any]:
        return _image_stamp(ctx, entry, state, current)

    await occ_update_one(
        ctx.opensearch,
        vector_excludes=await vector_source_excludes('images'),
        doc_id=image_id,
        merger=merger,
        index=ctx.images_index,
        writer_id=ctx.writer,
    )


@dataclasses.dataclass
class _Rejected:
    """An image that could not be imported: why, and whether it counts as failed or skipped."""

    outcome: Literal['failed', 'skipped']
    kind: str
    message: str = ''


@dataclasses.dataclass
class _Loaded:
    """An entry's photo, identified and sized by the engine: ``detections`` are the project's
    detector boxes when the import runs one (the engine's detect call also sized the photo)."""

    img: ImageContext
    file: PhotoFile
    detections: list[DetectedItem]


async def _ingest_entry_image(
    ctx: ImportContext, entry: ScanEntry, stored: dict[str, Any] | None
) -> _Loaded | _Rejected:
    """Load, identify and size the entry's image; a load error, an unreadable image or a declared
    size that disagrees with the engine's rejects the entry. ``stored`` is the image already known
    to hold this content, when the caller has it."""
    try:
        file, path = await load_photo(ctx, entry)
    except ImageLoadError as exc:
        return _Rejected('failed', exc.kind, str(exc))

    service = ctx.service
    identity = await service.identify(
        file.content,
        str(path),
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
        job = PhotoJob(file, str(path), ctx.options.source_tag)
        got = await read_capture(job, new_photo=True)
        if isinstance(got, IngestResult):
            return _Rejected('failed', got.error_kind or 'image_unreadable', got.error or '')
        capture = got
    img = service.context_for(
        identity,
        file.content,
        str(path),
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
                'snapshot_index': p.snapshot_index,
                'holdout_prior': p.holdout_prior,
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
    ctx: ImportContext,
    entry: ScanEntry,
    state: str,
    created_image: Any,
    plan: ImagePlan,
    new: NewItems,
) -> None:
    """The per-image report counters that do not depend on the apply results."""
    if state == 'negative':
        report.negatives += 1
    elif state == 'unlabeled':
        report.unlabeled += 1
    report.images_created += 1 if created_image else 0
    report.images_reused += 0 if created_image else 1
    if ctx.freeze_test and entry.split == 'test':
        report.holdout_frozen += (
            len(new.labeled)
            + len(new.standalone)
            + len(new.parents)
            + sum(1 for p in plan.plans if p.action == 'updated')
        )


async def _import_one(
    ctx: ImportContext,
    entry: ScanEntry,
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
    entry = _resolve_stem(ctx, entry)
    boxes = split_boxes(ctx, entry)
    state = entry.label_state
    if state == 'labeled' and not boxes.items and not boxes.regions:
        state = 'unlabeled'  # every box was skipped: says nothing about the frame
    if boxes.items or boxes.regions:
        raise rejection(
            409,
            'import_labels_not_moved',
            'importing labels is not available yet: import labels move to the record store in '
            'lane S7a; import the photos without labels, or wait for that change',
        )

    loaded = await _ingest_entry_image(ctx, entry, stored)
    if isinstance(loaded, _Rejected):
        return await _reject(ctx, base, loaded, report)
    img = loaded.img
    created_image = prior.get('image_created') if prior else img.created
    now = now_iso()

    plan = await plan_image(ctx, entry, boxes, state, img, prior, loaded.detections)
    plans = plan.plans
    new = new_items(ctx, entry, plan, img, state, now)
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
    if ctx.enqueue_pending is not None:
        await ctx.enqueue_pending([img.image_id])
    await ctx.ledger.write_ahead(base['rel_path'], row)

    # ---- apply
    outcome = await ctx.service.index_items(img, new.all())
    if outcome.result.status == 'duplicate':
        return await _import_onto_stored(ctx, entry, prior, img, base)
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
    try:
        if not img.created:
            await _stamp_existing_image(ctx, img.image_id, entry, state)
        await stamp_matched_noops(ctx, plans)
        updates = await apply_item_updates(ctx, entry, plans, now)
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

        ledger_boxes: list[dict[str, Any]] = []
        await _write_regions(ctx, entry, plan.attach, parent_keys, state, now, report, ledger_boxes)

        if plan.merge_plan is not None:
            await note_matches(ctx, plan.merge_plan)
            _tally_proposals(report, entry, plan.merge_plan, len(machine_ids))
    except NestedLimitError as exc:
        # The item holds too many nested documents (k-NN issue 3623): this image's rows are
        # refused and reported, never truncated.
        return await _failed(ctx, base, ERROR_CODE, str(exc), report)

    _count_plans(report, plans, updates, n_labeled)
    report.parents_detected += n_parent
    report.standalone_regions += n_standalone
    ledger_boxes.extend(
        {'crop_id': cid, 'box_id': 'b1', 'bbox_norm': list(box.bbox_norm)}
        for cid, box in zip(standalone_ids, plan.attach.standalone, strict=True)
    )
    _tally_image(report, ctx, entry, state, created_image, plan, new)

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
    return await _import_one(ctx, entry, prior, stored)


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


async def _write_regions(
    ctx: ImportContext,
    entry: ScanEntry,
    attach: Any,
    parent_keys: set[str],
    state: str,
    now: str,
    report: ImportReport,
    ledger_boxes: list[dict[str, Any]],
) -> None:
    by_parent: dict[str, list[LabelBox]] = {}
    for a in attach.attachments:
        by_parent.setdefault(a.parent_key, []).append(a.box)
    negative_ok = ctx.options.region_negatives and state in ('labeled', 'negative')
    targets = list(by_parent)
    if negative_ok:
        targets += [k for k in sorted(parent_keys) if k not in by_parent]
    for key in targets:
        write = await region_labels.write_parent_regions(
            ctx, entry, key, by_parent.get(key, []), now
        )
        if write.outcome == 'locked':
            report.label_conflicts_locked += 1
            continue
        report.boxes_written += len(write.boxes)
        ledger_boxes.extend({'crop_id': key, **b} for b in write.boxes)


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
    ctx: ImportContext, entries: list[ScanEntry], priors: dict[str, dict[str, Any] | None]
) -> ImportReport:
    """Import one chunk of claimed images; returns its report. ``priors`` maps an image's
    ``rel_path`` to the write-ahead row an earlier attempt left on it."""
    total = ImportReport()
    if ctx.source_format == 'openprocessor_export':
        ctx.stem_resolutions = await resolve_stems(
            ctx.opensearch, entries, images_index=ctx.images_index, items_index=ctx.items_index
        )
    for entry in entries:
        total.add(await _import_one(ctx, entry, priors.get(entry.rel_path)))
    for index in (ctx.images_index, ctx.items_index):
        await ctx.opensearch.indices.refresh(index=index)
    return total


__all__ = ['import_chunk']
