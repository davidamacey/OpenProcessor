"""The full-image SAM 3 pass: run an active prompt set on one stored photo and
write every surviving hit as a normal item on the record.

One function, :func:`run_open_vocab_image`, serves the reprocess scope, the drain and the ingest-time
hook. The segmenter call is injected (the API process and the tests pass different callables); what
it raises on an outage is :class:`~src.services.detection.segmenter_http.SegmenterCallError`, which
aborts the photo BEFORE anything is written or deleted: an outage is never "no hit", and the photo
stays as it was.

Writing goes through the same :func:`~src.services.curation.ingest_index.index_items` ingest uses,
with an :class:`~src.services.curation.ingest_index.OpenVocabOrigin` and a
:class:`~src.services.curation.ingest_rerun.Replaces` of the set: under the photo lock the set's
earlier detections are deleted (the prompts of targets the gate skipped stay, they were not looked at)
and the new ones attached, each with the class opinion of its target. A person's claims survive and
find their subject again; a hit overlapping an item a person decided is dropped and counted.
"""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from src.clients import photo_path_keys
from src.config.project_context import current_project_id
from src.core.logging import get_logger
from src.db.repos.rerun_reads import PhotoItem, photo_items
from src.db.session import async_session_factory, project_tx
from src.domain.derived_keys import MAX_CUT_MAX_SIDE
from src.domain.ingest_class_sources import OPEN_VOCAB_CLASS_SOURCE, OPEN_VOCAB_TARGET_CLASS_SOURCE
from src.services.classes.registry import get_class_registry
from src.services.classes.resolve import ResolvedClass, ensure_class_by_name
from src.services.curation.derived_files import (
    CropCut,
    DerivedPhoto,
    DerivedRenderError,
    crop_store_keys,
    derived_bytes,
)
from src.services.curation.engine_detect import (
    frame_for_items,
    oriented_size,
    photo_file_for_key,
    reprocess_context,
)
from src.services.curation.ingest_index import OpenVocabOrigin, index_items
from src.services.curation.ingest_rerun import Replaces
from src.services.curation.item_doc import DetectedItem
from src.services.curation.metrics import (
    OP_OPEN_VOCAB_CALL_SECONDS,
    OP_OPEN_VOCAB_HITS_DROPPED_TOTAL,
    OP_OPEN_VOCAB_ITEMS_WRITTEN_TOTAL,
    OP_SEGMENTER_GATE_DECISIONS_TOTAL,
)
from src.services.curation.reprocess_detect import REPROCESS_SOURCE
from src.services.detection import segmenter_latency
from src.services.detection.geometry import crop_id, stored_bbox_norm
from src.services.detection.open_vocab_select import (
    ExistingBox,
    Hit,
    OpenVocabSelection,
    select_open_vocab_hits,
)
from src.services.detection.segmenter_gate import GateDecision, GateSubject, HitRateTracker, decide
from src.services.detection.segmenter_http import SegmenterCallError, SegmentPrompt
from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from src.db.repos.rerun_reads import StoredPhoto
    from src.domain.content_ref import PhotoFile
    from src.services.curation.ingest import CurationIngestService
    from src.services.curation.open_vocab_gate import VlmVisibleFn
    from src.services.detection.cascade_detect.candidate import RegionCandidate
    from src.services.detection.open_vocab_set import OpenVocabSet, OpenVocabTarget

logger = get_logger(__name__)

#: ``class_detector`` stamped on every hit (the segmenter, not a profile).
OPEN_VOCAB_DETECTOR = 'sam3'
OPEN_VOCAB_DETECTOR_VERSION = '1'
#: Registry group of classes created by a prompt target.
OPEN_VOCAB_CLASS_GROUP = 'open_vocab'
_POLYGON_DECIMALS = 5
_WHOLE_FRAME = (0.0, 0.0, 1.0, 1.0)


class SegmentImage(Protocol):
    """One call per image: every prompt of the pass, answered in the prompts' order. A prompt that
    could not be answered is a ``SegmenterCallError`` for the whole call, never an empty list."""

    async def __call__(
        self,
        jpeg: bytes,
        prompts: Sequence[SegmentPrompt],
        /,
        *,
        return_masks: bool,
    ) -> list[list[RegionCandidate]]: ...


@dataclass
class OpenVocabImageResult:
    """What one image's pass did: ``calls`` is the segmenter calls spent (one, with every prompt that
    ran, or none when the gate skipped them all). ``dropped`` counts every discarded candidate
    by reason (the select reasons plus ``id_collision``)."""

    calls: int = 0
    hits: int = 0
    written: int = 0
    removed: int = 0
    locked_untouched: int = 0
    sampled: int = 0
    dropped: Counter[str] = field(default_factory=Counter)
    #: Targets the gate did not spend a call on, by ``tier<N>_<reason>``.
    skipped: Counter[str] = field(default_factory=Counter)

    def as_counts(self) -> dict[str, int]:
        return {
            'calls': self.calls,
            'hits': self.hits,
            'written': self.written,
            'removed': self.removed,
            'locked_untouched': self.locked_untouched,
            'gate_sampled': self.sampled,
            **{f'dropped_{k}': v for k, v in sorted(self.dropped.items())},
            **{f'skipped_gate_{k}': v for k, v in sorted(self.skipped.items())},
        }


@dataclass(frozen=True)
class SegmenterFrame:
    """The picture the segmenter is asked about: a JPEG of the whole photo, its long side at most
    the set's ``image_max_side`` (never enlarged). It is the whole frame, so the normalized
    coordinates the segmenter returns need no projection: scaling preserves them. ``width`` and
    ``height`` are the photo's oriented size, not the JPEG's."""

    jpeg: bytes
    width: int
    height: int


@dataclass(frozen=True)
class StoredFrame(SegmenterFrame):
    """A stored photo as the segmenter sees it, with the file the engine reads by its key."""

    file: PhotoFile


async def load_stored_frame(photo: StoredPhoto, max_side: int) -> StoredFrame:
    """The stored photo for the segmenter: its oriented size from the photo front and the
    whole-frame cut the engine writes (``derived_files``), read as bytes. The engine reads the photo
    by its key.

    Raises:
        ValueError: the photo cannot be read.
        DerivedBusyError: the engine cannot write the cut now (a retry can succeed).
    """
    path = photo_path_keys.kept_location(photo.storage_key)
    file = await photo_file_for_key(photo.storage_key, dimensions=True)
    if file is None:
        raise ValueError(f'the stored image could not be read: {photo.storage_key!r}')
    try:
        width, height = oriented_size(file)
    except ValueError as exc:
        raise ValueError(f'the stored image could not be read: {photo.storage_key!r}') from exc
    cut = CropCut(_WHOLE_FRAME, max_side=min(max_side, MAX_CUT_MAX_SIDE))
    try:
        [key] = await crop_store_keys(
            DerivedPhoto(photo.image_id, path, storage_key=photo.storage_key), [cut]
        )
        jpeg = await asyncio.to_thread(derived_bytes, key)
    except (FileNotFoundError, DerivedRenderError, OSError) as exc:
        raise ValueError(f'the stored image could not be read: {photo.storage_key!r}') from exc
    return StoredFrame(jpeg, width, height, file)


def polygon_points(candidate: RegionCandidate) -> list[list[float]] | None:
    """The candidate's mask outline as ``[x, y]`` points rounded for storage, or ``None`` without a mask."""
    if candidate.mask_polygon is None:
        return None
    return [
        [round(x, _POLYGON_DECIMALS), round(y, _POLYGON_DECIMALS)]
        for x, y in candidate.mask_polygon
    ]


async def resolve_target_classes(names: Iterable[str]) -> dict[str, ResolvedClass]:
    """Each name's class in the bound project's registry, by the name as given: the class that holds or
    held it (a renamed class is not made again under its old name), else one created under the
    open-vocabulary group. A name of a deprecated class is left out."""
    registry = get_class_registry()
    found = {
        name: await ensure_class_by_name(
            registry,
            normalize_class_name(name),
            group=OPEN_VOCAB_CLASS_GROUP,
            notes='created by an open-vocabulary pass',
            accept_former=True,
        )
        for name in set(names)
    }
    return {name: c for name, c in found.items() if not c.deprecated}


def open_vocab_origin(ov: OpenVocabSet, revision: int | None) -> OpenVocabOrigin:
    """The run of ``ov`` at ``revision`` as its hits' box origin: the analyser of kind
    ``open_vocab`` named by the set and revision, configured by the segmenter and the set's body."""
    return OpenVocabOrigin(
        set_name=ov.name,
        revision='' if revision is None else str(revision),
        params={
            'segmenter': OPEN_VOCAB_DETECTOR,
            'segmenter_version': OPEN_VOCAB_DETECTOR_VERSION,
            'set': asdict(ov),
        },
    )


def _detected(
    hit: Hit,
    target: OpenVocabTarget,
    origin: OpenVocabOrigin,
    registry_class: ResolvedClass | None,
    width: int,
    height: int,
) -> DetectedItem:
    x1, y1, x2, y2 = hit.candidate.bbox_norm
    extra: dict[str, Any] = {'source_prompt': hit.prompt}
    polygon = polygon_points(hit.candidate) if target.mask else None
    if polygon is not None:
        extra['mask_polygon'] = polygon
    set_name, revision = origin.pair
    return DetectedItem(
        bbox_pixel=(x1 * width, y1 * height, x2 * width, y2 * height),
        score=hit.candidate.score,
        class_id=registry_class.class_id if registry_class else None,
        class_name=registry_class.class_name if registry_class else None,
        class_source=OPEN_VOCAB_TARGET_CLASS_SOURCE if registry_class else OPEN_VOCAB_CLASS_SOURCE,
        # No class (discovery mode, or a target class since retired): its name, else the prompt,
        # names the proposal.
        proposal_name=None if registry_class else (hit.class_name or hit.prompt),
        box_detector=set_name,
        box_detector_version=revision,
        class_detector=OPEN_VOCAB_DETECTOR,
        class_detector_version=OPEN_VOCAB_DETECTOR_VERSION,
        extra_fields=extra,
    )


async def _segment_targets(
    segment: SegmentImage, jpeg: bytes, targets: tuple[OpenVocabTarget, ...]
) -> list[list[RegionCandidate]]:
    """One segmenter call for the image with every target's prompt (the segmenter encodes the image
    once); the candidates of each target, in the targets' order. A polygon is asked for when any
    target wants one, and :func:`_detected` keeps it only for the targets that do."""
    if not targets:
        return []
    prompts = [SegmentPrompt(t.prompt, t.max_instances, t.min_score) for t in targets]
    started = time.monotonic()
    outcome = 'error'
    try:
        found = await segment(jpeg, prompts, return_masks=any(t.mask for t in targets))
        if len(found) != len(targets):
            raise SegmenterCallError('segmenter call failed: the reply answered too few prompts')
        outcome = 'hit' if any(found) else 'miss'
    finally:
        elapsed = time.monotonic() - started
        OP_OPEN_VOCAB_CALL_SECONDS.labels(outcome=outcome).observe(elapsed)
        if outcome != 'error':
            segmenter_latency.observe(elapsed, len(targets))
    return found


def _count_decision(decision: GateDecision) -> None:
    kind = 'sample' if decision.sampled else 'run' if decision.run else 'skip'
    OP_SEGMENTER_GATE_DECISIONS_TOTAL.labels(
        scope='image',
        decision=kind,
        tier=str(decision.tier or ''),
        reason=decision.reason or '',
    ).inc()


@dataclass
class GateContext:
    """What the segmenter gate may consult beyond the registry rules: the
    vision model (tier 2) and the hit-rate windows (tier 3, updated in place).
    Either may be absent: that tier then does not run."""

    vlm_visible: VlmVisibleFn | None = None
    tracker: HitRateTracker | None = None


@dataclass
class ImagePlan:
    """The read-only half of a pass on one image: which targets the gate let
    through, what the segmenter said and what survives selection and dedup.
    Shared by the writing runner and the per-image test route, so a test shows
    exactly what a run would keep."""

    selection: OpenVocabSelection
    ran: tuple[OpenVocabTarget, ...]
    skipped: list[tuple[OpenVocabTarget, GateDecision]]
    #: Targets that ran only as a tier-3 recovery sample.
    sampled: int
    #: Own items of this set already on the image: ``{crop_id: source_prompt}``.
    own_ids: dict[str, str | None]
    existing_ids: dict[str, str | None]
    locked_untouched: int


async def _existing(photo_key: int, set_name: str) -> list[PhotoItem]:
    async with async_session_factory()() as session, project_tx(session, current_project_id()):
        return await photo_items(session, photo_key, set_name)


async def plan_open_vocab_image(
    photo_key: int | None,
    jpeg: bytes,
    ov: OpenVocabSet,
    targets: tuple[OpenVocabTarget, ...],
    *,
    segment: SegmentImage,
    gate: GateContext | None = None,
    subject_names: Sequence[str | None] = (),
) -> ImagePlan:
    """Gate, segment and select for ``targets`` on ``jpeg`` (a :class:`SegmenterFrame`'s picture)
    against the photo's items. Writes nothing. Raises ``SegmenterCallError`` on an outage.

    ``subject_names`` are class names the gate's first tier counts besides the photo's items (a
    kept video still has no photo row: its boxes stand in; ``photo_key`` is ``None`` there)."""
    gate = gate or GateContext()
    items = [] if photo_key is None else await _existing(photo_key, ov.name)
    existing: list[ExistingBox] = []
    own: dict[str, str | None] = {}
    existing_ids: dict[str, str | None] = {}
    names: list[str | None] = list(subject_names)
    locked_count = 0
    for item in items:
        names.append(item.class_name)
        if item.own_prompt is not None and not item.locked:
            own[item.crop_id] = item.own_prompt
            continue
        existing_ids[item.crop_id] = item.class_name
        existing.append(
            ExistingBox(
                bbox_norm=item.bbox,
                class_name=item.class_name,
                locked=item.locked,
                detector_bbox_norm=item.detector_bbox,
            )
        )
        locked_count += int(item.locked)

    subject = GateSubject(names=tuple(names))
    precheck = ov.gating.tier2_vlm_precheck and gate.vlm_visible is not None
    hit_cfg = ov.gating.tier3_hit_rate

    async def decision_for(t: OpenVocabTarget) -> GateDecision:
        ask = gate.vlm_visible
        return await decide(
            enabled=t.enabled,
            parent_classes=t.parent_classes,
            subject=subject,
            vlm_visible=(lambda: ask(jpeg, t.prompt)) if precheck and ask is not None else None,
            hit_rate=(gate.tracker, t.key, hit_cfg) if gate.tracker is not None else None,
        )

    decisions = await asyncio.gather(*(decision_for(t) for t in targets))
    for decision in decisions:
        _count_decision(decision)
    ran = tuple(t for t, d in zip(targets, decisions, strict=True) if d.run)
    skipped = [(t, d) for t, d in zip(targets, decisions, strict=True) if not d.run]

    candidates = await _segment_targets(segment, jpeg, ran)
    if gate.tracker is not None:
        for t, cands in zip(ran, candidates, strict=True):
            gate.tracker.record(t.key, hit=bool(cands), window=hit_cfg.window)
    selection = select_open_vocab_hits(
        [(t.rules(), c) for t, c in zip(ran, candidates, strict=True)],
        existing,
        dedup_iou=ov.dedup_iou,
    )
    return ImagePlan(
        selection,
        ran,
        skipped,
        sum(1 for d in decisions if d.run and d.sampled),
        own,
        existing_ids,
        locked_count,
    )


async def run_open_vocab_image(
    service: CurationIngestService,
    photo: StoredPhoto,
    ov: OpenVocabSet,
    *,
    revision: int | None,
    segment: SegmentImage,
    targets: tuple[OpenVocabTarget, ...] | None = None,
    gate: GateContext | None = None,
) -> OpenVocabImageResult:
    """Run ``targets`` (default: every enabled one) of ``ov`` on one stored photo and write the
    surviving hits. Raises ``ValueError`` for an unreadable photo, ``DerivedBusyError`` or
    ``EngineUnavailableError`` when the engine cannot take the photo now, and ``SegmenterCallError``
    on an outage; in every case nothing was written."""
    todo = ov.enabled_targets if targets is None else targets
    result = OpenVocabImageResult()
    if not todo:
        return result
    frame = await load_stored_frame(photo, ov.image_max_side)
    ctx = await reprocess_context(
        service,
        photo.image_id,
        photo_path_keys.kept_location(photo.storage_key),
        frame.file,
        REPROCESS_SOURCE,
        width=frame.width,
        height=frame.height,
    )

    plan = await plan_open_vocab_image(
        photo.photo_key, frame.jpeg, ov, todo, segment=segment, gate=gate
    )
    selection, own, existing_ids = plan.selection, plan.own_ids, plan.existing_ids
    result.calls = int(bool(plan.ran))
    result.locked_untouched = plan.locked_untouched
    result.dropped.update(reason for _hit, reason in selection.dropped)
    result.skipped.update(d.label for _t, d in plan.skipped)
    result.sampled = plan.sampled
    if not plan.ran:
        # Nothing was asked, so nothing is known: never write or remove.
        return result

    # An item's id is its (image, box): a hit on exactly the box of another
    # item would overwrite that item, so it is dropped before any write.
    seen: set[str] = set()
    kept: list[Hit] = []
    for h in selection.kept:
        cid = crop_id(
            photo.image_id, stored_bbox_norm(h.candidate.bbox_norm, ctx.width, ctx.height)
        )
        if cid in existing_ids or cid in seen:
            result.dropped['id_collision'] += 1
            continue
        seen.add(cid)
        kept.append(h)
    result.hits = len(kept)
    for reason, count in result.dropped.items():
        OP_OPEN_VOCAB_HITS_DROPPED_TOTAL.labels(reason=reason).inc(count)
    if not kept and not own:
        return result

    by_target = {(t.prompt, t.class_name): t for t in todo}
    resolved = await resolve_target_classes({h.class_name for h in kept if h.class_name})
    origin = open_vocab_origin(ov, revision)
    items = [
        _detected(
            h,
            by_target[(h.prompt, h.class_name)],
            origin,
            resolved.get(h.class_name),
            ctx.width,
            ctx.height,
        )
        for h in kept
    ]
    ctx.gpu_frame = await frame_for_items(
        service,
        frame.file,
        items,
        width=ctx.width,
        height=ctx.height,
        image_id=photo.image_id,
        whole_frame=False,
    )
    # A target the gate skipped was not looked at, so its earlier output stays.
    replaces = Replaces(
        open_vocab_set=ov.name, keep_prompts=tuple(sorted({t.prompt for t, _d in plan.skipped}))
    )
    outcome = await index_items(service, ctx, items, open_vocab=origin, replaces=replaces)
    if outcome.result.status != 'success':
        raise RuntimeError(outcome.result.error or 'index_items failed')
    result.written = len(outcome.created_ids)
    result.removed = outcome.removed
    OP_OPEN_VOCAB_ITEMS_WRITTEN_TOTAL.inc(result.written)
    return result


__all__ = [
    'OPEN_VOCAB_CLASS_GROUP',
    'OPEN_VOCAB_DETECTOR',
    'OPEN_VOCAB_DETECTOR_VERSION',
    'GateContext',
    'ImagePlan',
    'OpenVocabImageResult',
    'SegmentImage',
    'SegmenterFrame',
    'StoredFrame',
    'load_stored_frame',
    'open_vocab_origin',
    'plan_open_vocab_image',
    'polygon_points',
    'resolve_target_classes',
    'run_open_vocab_image',
]
