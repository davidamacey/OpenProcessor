"""Combine preview and plan (projects plan section 6): validate the request, read every source
on the record, resolve the name mapping, find duplicates by content, and report exactly what a run
would do. Writes nothing.

:func:`analyze` is the single computation behind ``POST /projects/combine/preview`` and the job's
persisted plan, so the two cannot disagree. A source is walked in pages of :data:`PREVIEW_PAGE`
photos through :func:`~src.services.projects.combine.source.read_page`; a photo is a duplicate of
an earlier source's photo when that source holds the same SHA-256 and its include rule keeps it,
the rule the copy applies.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.config.projects import is_valid_slug
from src.core.exceptions import RequestRejectedError
from src.db.repos import combine_reads
from src.db.repos.fold_load import load_registry
from src.db.repos.photo_provenance import provenance_of_photos_statement
from src.db.repos.photos import photos_by_sha256
from src.db.session import async_session_factory, project_tx
from src.services.projects.combine.dedup import Probe, decide_merges
from src.services.projects.combine.mapping import (
    CombineMapping,
    resolve_combine_mapping,
    suggest_combine_mapping,
)
from src.services.projects.combine.models import (
    MAX_SOURCES,
    CombineIssue,
    CombinePreview,
    CombineRequest,
)
from src.services.projects.combine.page_plan import probe_of
from src.services.projects.combine.source import CombineSourceError, read_page, split_and_negatives
from src.services.projects.combine.storage import KeyPlan, byte_cost, target_key
from src.services.projects.combine.warnings import embedding_model_mismatch, region_profiles_differ


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from src.config.projects import ProjectRecord
    from src.services.projects.combine.source import SourcePhoto

_SOURCE_STATUSES = frozenset({'active', 'archived'})
_CONFLICT_SAMPLES = 20
PREVIEW_PAGE = 5000
"""Photos per page of the preview's walk (the copy's own page is ``OP_COMBINE_PAGE_SIZE``)."""


@dataclass
class SourceStats:
    project: str
    images: int = 0
    items: int = 0
    labeled_items: int = 0
    holdout_images: int = 0
    classes: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class _Box:
    """One item as the merge rules of the preview see it, before the name mapping."""

    bbox: Sequence[float]
    class_name: str | None
    label_source: str | None
    class_source: str | None


@dataclass(frozen=True)
class _Pair:
    """A photo and the earlier source's photo it duplicates, with both photos' boxes."""

    source: int
    image_id: str
    priority: int
    priority_image_id: str
    incoming: tuple[_Box, ...]
    existing: tuple[_Box, ...]


@dataclass(frozen=True)
class _Earlier:
    """A source already walked: the record, its include rule and its class names by id."""

    record: ProjectRecord
    include: str
    names: Mapping[int, str]


@dataclass
class Analysis:
    request: CombineRequest
    records: list[ProjectRecord]
    mapping: CombineMapping
    stats: list[SourceStats]
    duplicates: dict[tuple[int, str], tuple[int, str]]
    holdout_images: int
    merged_items: int
    conflicts: int
    conflict_samples: list[dict[str, Any]]
    to_link_bytes: int
    to_copy_bytes: int
    errors: list[CombineIssue]
    warnings: list[CombineIssue]


# --------------------------------------------------------------- environment


async def resolve_sources(
    request: CombineRequest, *, ignore_job: str | None = None
) -> tuple[list[ProjectRecord], list[CombineIssue]]:
    """The source records, plus every environment error (unknown, not ready,
    busy, duplicated, too many, or the target slug itself). Preview, start
    and resume all gate on this one function; ``ignore_job`` is the combine
    job being resumed, which is not "busy" with itself."""
    from src.services.projects import busy
    from src.services.projects.registry import get_project_registry

    errors: list[CombineIssue] = []
    if len(request.sources) > MAX_SOURCES:
        errors.append(
            CombineIssue(
                code='too_many_sources',
                message=f'a combine takes at most {MAX_SOURCES} sources',
                detail={'max': MAX_SOURCES, 'given': len(request.sources)},
            )
        )
    registry = get_project_registry()
    await registry.ensure_fresh()
    records: list[ProjectRecord] = []
    seen: set[str] = set()
    for source in request.sources:
        slug = source.project
        if slug in seen:
            errors.append(
                CombineIssue(
                    code='duplicate_source',
                    project=slug,
                    message=f"'{slug}' is listed more than once",
                )
            )
            continue
        seen.add(slug)
        if slug == request.target.slug:
            errors.append(
                CombineIssue(
                    code='target_is_source',
                    project=slug,
                    message=f"'{slug}' is the target and cannot also be a source",
                )
            )
            continue
        record = registry.get(slug)
        if record is None:
            errors.append(
                CombineIssue(
                    code='source_not_found',
                    project=slug,
                    message=f"source project '{slug}' was not found",
                )
            )
        elif record.status not in _SOURCE_STATUSES:
            errors.append(
                CombineIssue(
                    code='source_not_ready',
                    project=slug,
                    message=f"'{slug}' is {record.status}",
                )
            )
        elif jobs := [
            j
            for j in busy.running_jobs(record)
            if not (j.kind == 'combine' and j.job_id == ignore_job)
        ]:
            errors.append(
                CombineIssue(
                    code='source_busy',
                    project=slug,
                    detail={'jobs': [f'{j.kind}:{j.job_id}' for j in jobs]},
                )
            )
        else:
            records.append(record)
    return records, errors


async def check_target(
    client: Any, request: CombineRequest
) -> tuple[list[CombineIssue], list[CombineIssue]]:
    """Target-side errors and warnings: slug, and the shard budget."""
    from src.services.projects import lifecycle
    from src.services.projects.registry import get_project_registry

    errors: list[CombineIssue] = []
    warnings: list[CombineIssue] = []
    slug = request.target.slug
    if not is_valid_slug(slug):
        errors.append(CombineIssue(code='slug_invalid', message=f"'{slug}' is not a valid slug"))
        return errors, warnings
    registry = get_project_registry()
    await registry.ensure_fresh()
    if registry.get(slug) is not None or slug in registry.retired_slugs():
        code = 'slug_retired' if slug in registry.retired_slugs() else 'slug_taken'
        errors.append(CombineIssue(code=code, message=f"'{slug}' cannot be used"))
        return errors, warnings
    try:
        warnings.extend(
            CombineIssue(
                code='shard_budget_high',
                severity='warning',
                message=w.get('message', ''),
                detail=w.get('detail') or {},
            )
            for w in await lifecycle._capacity_error_or_warning(client)
        )
    except RequestRejectedError as exc:
        detail: dict[str, Any] = exc.detail if isinstance(exc.detail, dict) else {}
        if detail.get('error') != 'shard_budget_exceeded':
            raise
        errors.append(
            CombineIssue(
                code='shard_budget_exceeded',
                message=str(detail.get('message', '')),
                detail={'capacity': detail.get('capacity')},
            )
        )
    return errors, warnings


# ------------------------------------------------------------------ analysis


def class_target(
    mapping: CombineMapping, project: str, class_name: str | None
) -> tuple[str, str | None]:
    """``(kind, target class name)`` of one source class name. An item with
    no class is ``('item', None)``: it is copied unclassed."""
    if class_name is None:
        return 'item', None
    target = mapping.per_source.get(project, {}).get(class_name)
    if target is None:
        return 'skip', None
    return target.kind, target.class_name


def probes_of(boxes: Sequence[_Box], mapping: CombineMapping, project: str) -> list[Probe]:
    """The mergeable (``item`` kind) boxes of one photo as merge probes."""
    probes: list[Probe] = []
    for box in boxes:
        kind, target = class_target(mapping, project, box.class_name)
        if kind == 'item' and len(box.bbox) == 4:
            probes.append(probe_of(box.bbox, target, box.label_source, box.class_source))
    return probes


async def _names_of(record: ProjectRecord) -> dict[int, str]:
    assert record.id is not None
    async with async_session_factory()() as session, project_tx(session, record.id):
        registry = await load_registry(session, record.id)
    return {c.class_id: c.name for c in registry.classes}


def _boxes_of_states(states: Sequence[Any], names: Mapping[int, str]) -> tuple[_Box, ...]:
    return tuple(
        _Box(
            s.bbox,
            None if s.class_id is None else names.get(s.class_id),
            s.label_source,
            s.class_source,
        )
        for s in states
    )


async def _earlier_hits(
    earlier: Sequence[_Earlier], shas: Sequence[bytes]
) -> dict[bytes, tuple[int, str, tuple[_Box, ...]]]:
    """For each sha an earlier source also holds and keeps: ``(source index, image id, boxes)`` of
    the first such source (P1 by sha, then its folded items and provenance by photo key)."""
    found: dict[bytes, tuple[int, str, tuple[_Box, ...]]] = {}
    for j, source in enumerate(earlier):
        wanted = [s for s in shas if s not in found]
        if not wanted:
            break
        assert source.record.id is not None
        async with async_session_factory()() as session, project_tx(session, source.record.id):
            held = await photos_by_sha256(session, source.record.id, wanted)
            keys = [k for k, _ in held.values()]
            _, states = await combine_reads.source_items(session, source.record.id, keys)
            rows = list(
                await session.execute(
                    provenance_of_photos_statement(
                        source.record.id, keys, kinds=('import', 'combine')
                    )
                )
            )
        by_photo: dict[int, list[Any]] = {}
        for state in states:
            by_photo.setdefault(state.photo_key, []).append(state)
        negative = {
            k for k in keys if split_and_negatives([r for r in rows if r.photo_key == k])[1]
        }
        for sha, (key, image_id) in held.items():
            states_of = by_photo.get(key, [])
            if source.include == 'validated_only':
                if key not in negative and not any(s.class_validated for s in states_of):
                    continue
                states_of = [s for s in states_of if s.class_validated]
            found[sha] = (j, image_id, _boxes_of_states(states_of, source.names))
    return found


def _is_holdout(photo: SourcePhoto) -> bool:
    return photo.split == 'test' or any(i.state.holdout for i in photo.items)


class _Walk:
    """What the walk of every source collects."""

    def __init__(
        self, request: CombineRequest, records: list[ProjectRecord], target: ProjectRecord
    ):
        self.request = request
        self.records = records
        self.target = target
        self.stats: list[SourceStats] = []
        self.pairs: list[_Pair] = []
        self.duplicates: dict[tuple[int, str], tuple[int, str]] = {}
        self.holdout: set[tuple[int, str]] = set()
        self.to_link = 0
        self.to_copy = 0
        self.errors: list[CombineIssue] = []
        self.earlier: list[_Earlier] = []

    async def run(self) -> None:
        for index, (source, record) in enumerate(
            zip(self.request.sources, self.records, strict=True)
        ):
            include = source.include.label_states
            stats = SourceStats(project=record.slug)
            try:
                await self._source(index, record, include, stats)
            except CombineSourceError as exc:
                self.errors.append(
                    CombineIssue(code=exc.code, project=record.slug, message=str(exc))
                )
            self.stats.append(stats)
            self.earlier.append(_Earlier(record, include, await _names_of(record)))

    async def _source(
        self, index: int, record: ProjectRecord, include: Any, stats: SourceStats
    ) -> None:
        after = 0
        while True:
            page = await read_page(
                record, after=after, limit=PREVIEW_PAGE, include=include, with_vectors=False
            )
            after = page.last_key
            hits = await _earlier_hits(self.earlier, [p.content_sha256 for p in page.photos])
            moved: list[tuple[KeyPlan, int]] = []
            for photo in page.photos:
                self._photo(index, record, stats, photo, hits.get(photo.content_sha256), moved)
            await asyncio.to_thread(self._cost, moved)
            if page.exhausted:
                return

    def _photo(
        self,
        index: int,
        record: ProjectRecord,
        stats: SourceStats,
        photo: SourcePhoto,
        hit: tuple[int, str, tuple[_Box, ...]] | None,
        moved: list[tuple[KeyPlan, int]],
    ) -> None:
        stats.images += 1
        if _is_holdout(photo):
            stats.holdout_images += 1
            self.holdout.add((index, photo.image_id))
        for item in photo.items:
            stats.items += 1
            stats.labeled_items += item.validated
            if item.class_name is not None:
                stats.classes[item.class_name] = stats.classes.get(item.class_name, 0) + 1
        if hit is None:
            self._bytes(record, photo, moved)
            return
        j, image_id, existing = hit
        self.duplicates[(index, photo.image_id)] = (j, image_id)
        incoming = tuple(
            _Box(i.state.bbox, i.class_name, i.state.label_source, i.state.class_source)
            for i in photo.items
        )
        self.pairs.append(_Pair(index, photo.image_id, j, image_id, incoming, existing))

    def _bytes(
        self, record: ProjectRecord, photo: SourcePhoto, moved: list[tuple[KeyPlan, int]]
    ) -> None:
        """A kept original or a dataset-import file is placed in the target (D4 a, b); any other
        key is shared as it is and costs nothing."""
        try:
            plan = target_key(photo.storage_key, source=record, target=self.target)
        except ValueError:
            return
        if plan.kind in ('kept', 'copied'):
            moved.append((plan, photo.size_bytes))

    def _cost(self, moved: list[tuple[KeyPlan, int]]) -> None:
        """Sort the page's bytes into linked and copied by the check the copy step makes (file
        system calls: run in a thread)."""
        for plan, size in moved:
            cost = byte_cost(plan)
            if cost == 'link':
                self.to_link += size
            elif cost == 'copy':
                self.to_copy += size


def _dedup_stats(
    request: CombineRequest,
    records: list[ProjectRecord],
    mapping: CombineMapping,
    pairs: list[_Pair],
) -> tuple[int, int, list[dict[str, Any]]]:
    """``(merged_items, conflicts, samples)`` of the boxes of duplicate photos, decided by the
    same rules the copy applies."""
    merged = conflicts = 0
    samples: list[dict[str, Any]] = []
    for pair in sorted(pairs, key=lambda p: (p.source, p.image_id)):
        mine, theirs = records[pair.source].slug, records[pair.priority].slug
        existing = probes_of(pair.existing, mapping, theirs)
        incoming = probes_of(pair.incoming, mapping, mine)
        for decision in decide_merges(existing, incoming, iou_min=request.dedup_iou):
            if decision.kind == 'merge':
                merged += 1
            elif decision.kind == 'conflict':
                conflicts += 1
                if len(samples) < _CONFLICT_SAMPLES:
                    other = existing[decision.existing or 0]
                    samples.append(
                        {
                            'image_id': pair.priority_image_id,
                            'kept': {'project': theirs, 'class': other.target_class},
                            'dropped': {
                                'project': mine,
                                'class': incoming[decision.incoming].target_class,
                            },
                        }
                    )
    return merged, conflicts, samples


async def analyze(
    client: Any,
    request: CombineRequest,
    records: list[ProjectRecord],
    *,
    target_keys: frozenset[str],
) -> Analysis:
    """Read the sources and compute the whole plan. ``records`` are in
    ``request.sources`` order, every source present."""
    del client
    from src.config.curation_accessors import base_curation_config
    from src.config.projects import new_project_record

    target = new_project_record(request.target.slug, base_curation_config())
    walk = _Walk(request, records, target)
    await walk.run()
    class_counts = {s.project: s.classes for s in walk.stats}
    registry_names = {
        r.slug: {c.class_name for c in await class_names_registry(r)} for r in records
    }
    mapping = resolve_combine_mapping(request, class_counts, registry_names)
    if walk.pairs and not mapping.errors:
        merged, conflicts, samples = _dedup_stats(request, records, mapping, walk.pairs)
    else:
        merged, conflicts, samples = 0, 0, []
    union = set(walk.holdout)
    for member, priority in walk.duplicates.items():
        if member in walk.holdout:
            union.discard(member)
            union.add(priority)
    warnings: list[CombineIssue] = []
    if conflicts:
        warnings.append(
            CombineIssue(
                code='label_conflicts',
                severity='warning',
                message=f'{conflicts} boxes disagree between sources; the first source wins',
                detail={'count': conflicts, 'samples': samples},
            )
        )
    if request.holdout == 'recompute' and any(s.holdout_images for s in walk.stats):
        warnings.append(
            CombineIssue(
                code='holdout_recompute_contamination',
                severity='warning',
                message='a source has a frozen test split; models trained on it may have seen '
                'the recomputed test images',
            )
        )
    warnings.extend(await embedding_model_mismatch(records, target_keys))
    warnings.extend(await region_profiles_differ(request, records))
    return Analysis(
        request=request,
        records=records,
        mapping=mapping,
        stats=walk.stats,
        duplicates=walk.duplicates,
        holdout_images=len(union),
        merged_items=merged,
        conflicts=conflicts,
        conflict_samples=samples,
        to_link_bytes=walk.to_link,
        to_copy_bytes=walk.to_copy,
        errors=[*walk.errors, *mapping.errors],
        warnings=warnings,
    )


async def class_names_registry(record: ProjectRecord) -> list[Any]:
    from src.services.curation.registry_access import project_registry

    return (await project_registry(record)).classes


# -------------------------------------------------------------- preview wire


async def source_state(record: ProjectRecord) -> dict[str, Any]:
    """What ``preview_sha`` pins of a source (P3): its registry revision, the newest item write,
    its newest photo key and its item total. A machine result rewritten on an existing item (a
    VLM opinion, a region re-run) is not pinned; a changed class mapping is, through the revision."""
    assert record.id is not None
    async with async_session_factory()() as session, project_tx(session, record.id):
        pin = await combine_reads.source_pin(session, record.id)
    return {
        'slug': record.slug,
        'revision': record.revision,
        'items_updated': pin.last_item_update,
        'photos_max': pin.last_photo_key,
        'items_total': pin.item_total,
    }


def compute_preview_sha(request: CombineRequest, states: list[dict[str, Any]]) -> str:
    canonical = json.dumps(
        {'request': request.model_dump(mode='json'), 'sources': states},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def _target_wire(analysis: Analysis, slug_available: bool) -> dict[str, Any]:
    mapping = analysis.mapping
    counts: dict[str, int] = {}
    origins: dict[str, list[dict[str, str]]] = {}
    for st in analysis.stats:
        for name, n in st.classes.items():
            target = mapping.per_source.get(st.project, {}).get(name)
            if target is not None and target.kind == 'item' and target.class_name:
                counts[target.class_name] = counts.get(target.class_name, 0) + n
                origins.setdefault(target.class_name, []).append(
                    {'project': st.project, 'class': name}
                )
    # A combine target is always new, so there is no "before": these are the
    # counts the finished target will have. An item with no class is copied
    # unclassed (class_target), so it counts even though no mapping names it.
    unclassed_raw = sum(st.items - sum(st.classes.values()) for st in analysis.stats)
    unclassed = unclassed_raw - analysis.merged_items
    images = sum(s.images for s in analysis.stats) - len(analysis.duplicates)
    items = sum(counts.values()) + unclassed - analysis.conflicts
    return {
        'slug': analysis.request.target.slug,
        'slug_available': slug_available,
        'classes': [
            {'id': i, 'name': n, 'count': counts.get(n, 0), 'from': origins.get(n, [])}
            for i, n in enumerate(mapping.target_classes)
        ],
        'projected_images': images,
        'projected_items': items,
        'unclassed_items': unclassed,
        'holdout_images': analysis.holdout_images,
    }


def build_preview(
    analysis: Analysis,
    *,
    errors: list[CombineIssue],
    warnings: list[CombineIssue],
    preview_sha: str,
    slug_available: bool,
) -> CombinePreview:
    mapping = analysis.mapping
    sources = []
    for st in analysis.stats:
        classes = []
        for name, n in sorted(st.classes.items()):
            target = mapping.per_source.get(st.project, {}).get(name)
            classes.append(
                {
                    'name': name,
                    'count': n,
                    'mapped_to': (target.class_name or target.kind) if target else None,
                }
            )
        sources.append(
            {
                'project': st.project,
                'images': st.images,
                'items': st.items,
                'labeled_items': st.labeled_items,
                'holdout_images': st.holdout_images,
                'classes': classes,
            }
        )
    counts = {s.project: s.classes for s in analysis.stats}
    return CombinePreview(
        ok=not errors,
        errors=errors,
        warnings=warnings,
        preview_sha=preview_sha,
        suggested_mapping=suggest_combine_mapping(analysis.request, counts),
        sources=sources,
        target=_target_wire(analysis, slug_available),
        dedup={
            'identical_images': len(analysis.duplicates),
            'merged_items': analysis.merged_items,
            'conflicts': analysis.conflicts,
            'conflict_samples': analysis.conflict_samples,
            'near_duplicate_pairs_estimate': None,
        },
        bytes={'to_link': analysis.to_link_bytes, 'to_copy': analysis.to_copy_bytes},
    )


__all__ = [
    'Analysis',
    'analyze',
    'build_preview',
    'check_target',
    'compute_preview_sha',
    'probes_of',
    'resolve_sources',
    'source_state',
]
