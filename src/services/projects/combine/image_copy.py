"""One page of source images into the target (projects plan section 6).

Every write is an ``index`` of a whole doc under a deterministic id (target
image id from the target path and hash, crop id from image id and box), so a
chunk redone after a crash rewrites the same docs and a merge into a
duplicate is recomputed to the same result.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.clients.photo_path import PhotoPathError, file_key, get_photo_path_client
from src.config.curation_roles import IndexRole
from src.config.nested_limit import NESTED_DOCS_LIMIT
from src.config.project_context import ProjectHasNoKeyError, bind_project
from src.domain.nested_limit import nested_doc_count
from src.services.curation.dataset_import.mapping import norm_class_name
from src.services.curation.dataset_import.project_source import item_class_name
from src.services.near_duplicates import content_key
from src.services.projects.combine.copy_docs import (
    is_store_original,
    link_or_copy,
    project_originals,
    target_image_path,
    transform_image,
    transform_item,
)
from src.services.projects.combine.dedup import Probe, decide_merges, trust_rank
from src.services.projects.combine.plan import class_target
from src.services.projects.combine.regions import attach_regions


if TYPE_CHECKING:
    from src.config.projects import ProjectRecord
    from src.config.region_fields import RegionFields
    from src.services.curation.dataset_import.project_source import SourceImage
    from src.services.projects.combine.mapping import CombineMapping
    from src.services.projects.combine.models import CombineRequest
    from src.services.projects.combine.spaces import SpaceCopy

_BULK_BATCH = 500
PendingEnqueue = Callable[[str, list[str]], Awaitable[None]]
"""``enqueue(level, member_ids)``: the near-duplicate pending rows (``added``) of a page, written
before the documents they describe."""


@dataclass
class CopyContext:
    client: Any
    job_id: str
    request: CombineRequest
    sources: list[ProjectRecord]
    target: ProjectRecord
    mapping: CombineMapping
    target_ids: dict[str, int]
    names: list[dict[int, str]]
    fields: RegionFields
    spaces: list[SpaceCopy]
    """Per source: which of its vectors the target can hold (:mod:`.spaces`)."""
    now: str
    duplicates: dict[tuple[int, str], tuple[int, str]]
    originals: dict[tuple[int, str], tuple[str, str]]
    """``(source index, image id) -> (path, imohash)`` of every duplicate's priority image."""
    enqueue_pending: PendingEnqueue
    location_policy: str
    """The target's ``location_policy``: a copied position is kept only as far as it allows."""
    containment: float = 0.9
    counts: Counter[str] = field(default_factory=Counter)
    over_limit_ids: list[str] = field(default_factory=list)
    """``origin_project:origin_item_id`` of every item not copied for holding too many nested
    documents (:func:`refuse_over_limit`); reported with the run."""

    @property
    def items_index(self) -> str:
        return self.target.resources.indexes[IndexRole.ITEMS]

    @property
    def images_index(self) -> str:
        return self.target.resources.indexes[IndexRole.IMAGES]


def _target_location(
    ctx: CopyContext, source_index: int, path: str, imohash: str
) -> tuple[str, str, Path | None]:
    """``(target path, target image id, file to link)``. Without dedup the id
    also names the source, so the same file arriving from two sources stays
    two images instead of overwriting one."""
    source = ctx.sources[source_index]
    tpath, link_src = target_image_path(
        path,
        source_upload_root=source.resources.upload_root,
        target_upload_root=ctx.target.resources.upload_root,
        source_originals=project_originals(source),
        target_originals=project_originals(ctx.target),
    )
    key = tpath if ctx.request.dedup == 'content_hash' else f'{source.slug}:{tpath}'
    return tpath, hashlib.sha256(f'{key}|{imohash}'.encode()).hexdigest()[:32], link_src


def map_negative_for(names: list[str], ctx: CopyContext, project: str) -> list[str]:
    """A reviewed negative's class names as target class names; a name the
    mapping skipped or turned into a region class does not carry over."""
    per_source = ctx.mapping.per_source.get(project, {})
    by_norm = {norm_class_name(n): n for n in ctx.target_ids}
    out: list[str] = []
    for name in names:
        target = per_source.get(name)
        resolved = (
            target.class_name
            if target and target.kind == 'item'
            else by_norm.get(norm_class_name(name))
        )
        if resolved and resolved not in out and (target is None or target.kind == 'item'):
            out.append(resolved)
    return out


def _holdout_flag(ctx: CopyContext, image: SourceImage) -> bool:
    return ctx.request.holdout == 'preserve_union' and image.is_holdout


def _class_of(
    ctx: CopyContext, source_index: int, item: dict[str, Any]
) -> tuple[str, tuple[int, str] | None]:
    """``(kind, (target id, target name))`` of a source item."""
    name = item_class_name(item, ctx.names[source_index])
    kind, target = class_target(ctx.mapping, ctx.sources[source_index].slug, name)
    if kind == 'item' and target is not None:
        return kind, (ctx.target_ids[target], target)
    return kind, None


def _item_docs(
    ctx: CopyContext, source_index: int, image: SourceImage, tid: str, tpath: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """``(item docs, region-class source items)`` of one image."""
    docs: list[dict[str, Any]] = []
    regions: list[dict[str, Any]] = []
    project = ctx.sources[source_index].slug
    for item in image.items:
        kind, target = _class_of(ctx, source_index, item)
        if kind == 'skip' or len(item.get('bbox_norm') or ()) != 4:
            ctx.counts['items_skipped'] += 1
        elif kind == 'region':
            regions.append(item)
        else:
            doc, dropped = transform_item(
                item,
                target_image_id=tid,
                target_image_path_=tpath,
                target_class=target,
                job_id=ctx.job_id,
                origin_project=project,
                now=ctx.now,
                spaces=ctx.spaces[source_index],
                fields=ctx.fields,
            )
            ctx.counts['embeddings_dropped'] += dropped
            docs.append(doc)
    return docs, regions


def _attach(
    ctx: CopyContext,
    parents: list[dict[str, Any]],
    regions: list[dict[str, Any]],
    image_id: str,
    image_path: str,
    project: str,
) -> list[dict[str, Any]]:
    """Place a source image's region-class items on ``parents`` (counting
    them) and return the standalone region docs."""
    attached, present, standalone = attach_regions(
        parents,
        regions,
        image_id=image_id,
        image_path=image_path,
        fields=ctx.fields,
        job_id=ctx.job_id,
        origin_project=project,
        containment=ctx.containment,
        iou_min=ctx.request.dedup_iou,
        now=ctx.now,
    )
    ctx.counts['regions_attached'] += attached
    ctx.counts['regions_already_present'] += present
    ctx.counts['regions_standalone'] += len(standalone)
    return standalone


def refuse_over_limit(ctx: CopyContext, docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``docs`` without the item documents at or over the nested-document limit
    (``src/domain/nested_limit.py``, OpenSearch k-NN issue 3623): such a document would be read
    back with another document's box vectors. It is not written, never truncated; it is counted
    in ``items_over_nested_limit`` and its id is kept for the report."""
    kept: list[dict[str, Any]] = []
    for doc in docs:
        if (
            nested_doc_count(doc, unread_box_vector_paths=[ctx.fields.box_embeddings], F=ctx.fields)
            >= NESTED_DOCS_LIMIT
        ):
            ctx.counts['items_over_nested_limit'] += 1
            ctx.over_limit_ids.append(
                _origin(doc) if doc.get('origin_item_id') else str(doc.get('crop_id'))
            )
        else:
            kept.append(doc)
    return kept


def _apply_holdout(docs: list[dict[str, Any]], flag: bool, mode: str) -> None:
    for doc in docs:
        if mode == 'preserve_union':
            doc['test_holdout'] = bool(doc.get('test_holdout')) or flag
        else:
            doc['test_holdout'] = False


async def _bulk(ctx: CopyContext, ops: list[dict[str, Any]]) -> None:
    """``ops``: ``{'index': name, 'id': ..., 'doc': ...}`` rows, written to
    the target in batches."""
    with bind_project(ctx.target):
        for start in range(0, len(ops), _BULK_BATCH):
            body: list[dict[str, Any]] = []
            for op in ops[start : start + _BULK_BATCH]:
                body.append({'index': {'_index': op['index'], '_id': op['id']}})
                body.append(op['doc'])
            resp = await ctx.client.bulk(body=body, refresh=False)
            if resp.get('errors'):
                failed = [r for r in resp.get('items', []) if (r.get('index') or {}).get('error')]
                raise RuntimeError(f'target bulk write failed: {failed[:3]}')


async def _target_items(ctx: CopyContext, image_id: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    cursor: list[Any] | None = None
    with bind_project(ctx.target):
        while True:
            body: dict[str, Any] = {
                'size': 500,
                'query': {'bool': {'filter': [{'term': {'image_id': image_id}}]}},
                'sort': [{'crop_id': 'asc'}],
            }
            if cursor is not None:
                body['search_after'] = cursor
            hits = (
                (await ctx.client.search(index=ctx.items_index, body=body)).get('hits') or {}
            ).get('hits') or []
            out.extend(h.get('_source') or {} for h in hits)
            if len(hits) < 500:
                return out
            cursor = hits[-1].get('sort')


def _origin(doc: dict[str, Any]) -> str:
    return f'{doc.get("origin_project")}:{doc.get("origin_item_id")}'


async def _keep_original(ctx: CopyContext, source_file: Path) -> None:
    """Copy a kept original into the target's part of the store through the front, so each project
    owns its object. A refused item fails the image as a failed link does."""
    if ctx.target.lock_key is None:
        raise ProjectHasNoKeyError(f"project '{ctx.target.slug}' has no lock_key")
    key = file_key(str(source_file))
    (kept,) = await get_photo_path_client().keep(ctx.target.lock_key, [key])
    if isinstance(kept, PhotoPathError):
        raise RuntimeError(f'keep of {key} failed: {kept.kind}: {kept.detail}')
    ctx.counts['files_kept' if kept.created else 'files_exists'] += 1


async def _place_file(ctx: CopyContext, source_index: int, source_file: Path, tpath: str) -> None:
    if is_store_original(source_file, project_originals(ctx.sources[source_index])):
        await _keep_original(ctx, source_file)
        return
    linked = await asyncio.to_thread(link_or_copy, source_file, Path(tpath))
    ctx.counts[f'files_{linked}'] += 1


def _kept_sha256(ctx: CopyContext, source_index: int, link_src: Path | None) -> str | None:
    """The SHA-256 of a kept original (its file name is the content key). Only when the copy is
    deduplicated by content: the SHA-256 is unique in a project, and without dedup the same bytes
    can arrive as two images."""
    if (
        link_src is None
        or ctx.request.dedup != 'content_hash'
        or not is_store_original(link_src, project_originals(ctx.sources[source_index]))
    ):
        return None
    return link_src.name


async def _copy_image(
    ctx: CopyContext, source_index: int, image: SourceImage
) -> list[dict[str, Any]]:
    project = ctx.sources[source_index].slug
    tpath, tid, link_src = _target_location(ctx, source_index, image.path, image.imohash)
    if link_src is not None:
        await _place_file(ctx, source_index, link_src, tpath)
    with bind_project(ctx.target):
        await content_key.record_copy_bound(
            image.imohash,
            tid,
            tpath,
            (await asyncio.to_thread(Path(tpath).stat)).st_size,
            _kept_sha256(ctx, source_index, link_src),
        )
    negative_for = (
        map_negative_for(list(image.doc.get('negative_for') or []), ctx, project)
        if image.is_negative
        else None
    )
    ops = [
        {
            'index': ctx.images_index,
            'id': tid,
            'doc': transform_image(
                image.doc,
                target_image_id=tid,
                target_image_path_=tpath,
                job_id=ctx.job_id,
                origin_project=project,
                now=ctx.now,
                spaces=ctx.spaces[source_index],
                negative_for=negative_for,
                location_policy=ctx.location_policy,
            ),
        }
    ]
    docs, regions = _item_docs(ctx, source_index, image, tid, tpath)
    standalone = _attach(ctx, docs, regions, tid, tpath, project)
    all_docs = refuse_over_limit(ctx, [*docs, *standalone])
    _apply_holdout(all_docs, _holdout_flag(ctx, image), ctx.request.holdout)
    ops.extend({'index': ctx.items_index, 'id': d['crop_id'], 'doc': d} for d in all_docs)
    ctx.counts['images_copied'] += 1
    ctx.counts['items_copied'] += len(all_docs)
    return ops


def _attach_to_target(
    ctx: CopyContext,
    existing: list[dict[str, Any]],
    changed: dict[str, dict[str, Any]],
    added: list[dict[str, Any]],
    regions: list[dict[str, Any]],
    location: tuple[str, str],
    origin: tuple[int, SourceImage],
) -> list[dict[str, Any]]:
    """Attach a duplicate image's region boxes to the target's item docs
    (existing ones are copied into ``changed`` only when a box lands on
    them); returns the standalone region docs, which are new target docs."""
    tid, tpath = location
    source_index, image = origin
    parents = [
        changed.get(d['crop_id']) or copy.deepcopy(d)
        for d in existing
        if not d.get('import_standalone_region')
    ]
    originals = {d['crop_id']: d for d in existing}
    standalone = _attach(
        ctx, [*parents, *added], regions, tid, tpath, ctx.sources[source_index].slug
    )
    for parent in parents:
        if parent != originals[parent['crop_id']]:
            changed[parent['crop_id']] = parent
    _apply_holdout(standalone, _holdout_flag(ctx, image), ctx.request.holdout)
    return standalone


async def _merge_duplicate(
    ctx: CopyContext, source_index: int, image: SourceImage
) -> list[dict[str, Any]]:
    """Attach a duplicate image's boxes to the priority copy already in the
    target (see :func:`decide_merges`)."""
    pri_index, pri_id = ctx.duplicates[(source_index, image.image_id)]
    path, imohash = ctx.originals[(pri_index, pri_id)]
    tpath, tid, _ = _target_location(ctx, pri_index, path, imohash)
    existing = await _target_items(ctx, tid)
    probes = [Probe(tuple(d['bbox_norm']), d.get('class_name'), trust_rank(d)) for d in existing]
    docs, regions = _item_docs(ctx, source_index, image, tid, tpath)
    _apply_holdout(docs, _holdout_flag(ctx, image), ctx.request.holdout)
    changed: dict[str, dict[str, Any]] = {}
    added: list[dict[str, Any]] = []
    incoming = [Probe(tuple(d['bbox_norm']), d.get('class_name'), trust_rank(d)) for d in docs]
    for decision in decide_merges(probes, incoming, iou_min=ctx.request.dedup_iou):
        new = docs[decision.incoming]
        if decision.kind == 'union':
            added.append(new)
            continue
        base = existing[decision.existing or 0]
        keep = changed.setdefault(base['crop_id'], dict(base))
        if decision.kind == 'conflict':
            keep['combine_conflict'] = True
            keep['combine_conflict_origins'] = sorted(
                {*keep.get('combine_conflict_origins', [_origin(keep)]), _origin(new)}
            )
            ctx.counts['items_conflicts'] += 1
            continue
        merged_from = sorted({*keep.get('combine_merged_origins', [_origin(keep)]), _origin(new)})
        if decision.take_incoming_label:
            flags: dict[str, Any] = {
                k: keep[k] for k in ('combine_conflict', 'combine_conflict_origins') if k in keep
            }
            keep.clear()
            keep.update({**new, 'crop_id': base['crop_id'], 'bbox_norm': base['bbox_norm']})
            keep.update(flags)
        keep['combine_merged_origins'] = merged_from
        ctx.counts['items_merged'] += 1
    added.extend(
        _attach_to_target(
            ctx, existing, changed, added, regions, (tid, tpath), (source_index, image)
        )
    )
    flag = _holdout_flag(ctx, image)
    added = refuse_over_limit(ctx, added)
    final = [*refuse_over_limit(ctx, list(changed.values())), *added]
    untouched = [d for d in existing if d['crop_id'] not in changed]
    if flag:
        for doc in (*final, *untouched):
            doc['test_holdout'] = True
        final = [*final, *untouched]
    ops = [{'index': ctx.items_index, 'id': d['crop_id'], 'doc': d} for d in final]
    ctx.counts['images_duplicate'] += 1
    ctx.counts['items_copied'] += len(added)
    return ops


async def _enqueue_near_duplicates(ctx: CopyContext, ops: list[dict[str, Any]]) -> None:
    """One ``added`` pending row per copied image and item, before the write that adds them."""
    for level, index in (('image', ctx.images_index), ('item', ctx.items_index)):
        ids = [op['id'] for op in ops if op['index'] == index]
        if ids:
            await ctx.enqueue_pending(level, ids)


async def copy_page(ctx: CopyContext, source_index: int, images: list[SourceImage]) -> Counter[str]:
    """Copy (or merge) one page; returns this page's counters."""
    before = Counter(ctx.counts)
    ops: list[dict[str, Any]] = []
    if any((source_index, i.image_id) in ctx.duplicates for i in images):
        with bind_project(ctx.target):
            await ctx.client.indices.refresh(index=ctx.items_index)
    for image in images:
        if (source_index, image.image_id) in ctx.duplicates:
            ops.extend(await _merge_duplicate(ctx, source_index, image))
        else:
            ops.extend(await _copy_image(ctx, source_index, image))
    await _enqueue_near_duplicates(ctx, ops)
    await _bulk(ctx, ops)
    return ctx.counts - before


__all__ = ['CopyContext', 'copy_page', 'map_negative_for']
