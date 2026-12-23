"""Auto-split sub-module of the curation detection worker.

See ``scripts/curation/worker/__main__.py`` for the entry point and
the ``scripts/curation/worker/`` package for the rest of the split.
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.config import TERMINAL_STATUSES, RegionStatus, get_curation_config
from src.config.frame_engine import frame_engine_url
from src.core.logging import get_logger
from src.services.curation.derived_files import (
    DerivedPhoto,
    DerivedRenderError,
    crop_store_key,
    derived_bytes,
)
from src.services.detection.profile_registry import get_active_region_profile
from src.services.jobs.gpu_pause import vlm_paused


if TYPE_CHECKING:
    from collections.abc import Sequence

    from scripts.curation.worker.verify import TaskBoxInput
    from src.config import DetectionProfile
    from src.config.projects import ProjectRecord
    from src.domain.region_boxes import RegionBox
    from src.services.curation.assist.slot_write import RunMeta
    from src.services.curation.item_cuts import ItemCuts
    from src.services.detection.crop_quality import BoxQuality
    from src.services.detection.region_text import OcrLine
    from src.services.labeling.vlm_client import VlmIdentity


logger = get_logger('curation_worker')

# Stored ``region_source`` / ``candidate_source`` provenance values are
# defined in src/config/region_source.py (imported above) so both this
# worker and the API router (region_vocabulary.py) share one source of
# truth without a scripts -> src layering violation.

# The default server of the standalone worker's pool (`--frame-engine`); the pool's router follows
# the active serving profile.
DEFAULT_FRAME_ENGINE = frame_engine_url()
DEFAULT_SEGMENTER_URL = os.environ.get('OP_SEGMENTER_URL', 'http://sam3:8000')
# Dual-GPU SAM3: OP_SEGMENTER_URLS=http://sam3-gpu0:8000,http://sam3-gpu1:8000
# When set, the worker round-robins requests across all listed URLs so
# the parallelism across GPUs adds up. OP_SEGMENTER_URL is the
# single-URL fallback when OP_SEGMENTER_URLS is unset.
DEFAULT_SEGMENTER_URLS = os.environ.get('OP_SEGMENTER_URLS', '').strip()


class RegionProfileNotConfiguredError(RuntimeError):
    """The worker's region cascade ran with no active region profile."""


def region_profile() -> DetectionProfile:
    """The deployment's active region :class:`DetectionProfile`.

    The bound project's active region profile (see
    :mod:`src.services.detection.profile_registry`). :func:`run` refuses to
    start the cascade without one, so reaching this with none configured
    is a programming error, not a deployment state.
    """
    profile = get_active_region_profile()
    if profile is None:
        msg = (
            'no region profile is active for this project -- activate one on the Region profiles '
            'screen to enable region detection'
        )
        raise RegionProfileNotConfiguredError(msg)
    return profile


STATUS_PENDING_DETECTION = RegionStatus.PENDING_DETECTION
STATUS_PENDING_VERIFICATION = RegionStatus.PENDING_VERIFICATION

# Terminal statuses the worker MUST NOT override.
_TERMINAL_STATUSES: frozenset[str] = TERMINAL_STATUSES


# =============================================================================
# _ItemTask
# =============================================================================


@dataclass
class _ItemTask:
    """One item pulled from the record store + its in-flight detector results."""

    crop_id: str
    # The photo's key (``source/...`` or ``store/...``): the front and the engine read it by the key,
    # which a photo kept in a bucket store needs (it has no local path).
    storage_key: str
    item_bbox_norm: tuple[float, float, float, float]
    region_status: str | None
    class_name: str
    # The ingest detector's own label when the item has no class yet.
    proposal_name: str = ''
    # Dead field -- nothing writes or maps a ``group`` item field, so
    # this was always empty in production. Kept (default '', never read by
    # _is_secondary_shape) purely for source/test-fixture back-compat;
    # cascade.py's _fetch_pending no longer requests it from the record store.
    group: str = ''
    # X-Request-ID carried over from the HTTP ingest call that produced
    # this crop ('-' for non-HTTP ingests). Bound to structlog contextvars
    # in every consumer's per-task processing block so worker logs can
    # be joined back to the originating request (Phase 4a).
    request_id: str = '-'
    # Cohort marker. ``coco_yolo11_proposal`` means the primary
    # classifier missed and we fell back to a generic proposal — these
    # crops still need a class label, so combining class + region-verify
    # + OCR in one ``VlmLabeler.label_combined`` call cuts ~2 round-trips
    # per crop.
    class_source: str = ''
    # Primary classifier confidence (or fallback proposal score) at
    # ingest time. Used by the combined-call cohort gate to decide
    # whether a low-confidence crop should re-ask the VLM (low conf) or
    # take the legacy two-call path (high conf, class trusted).
    class_confidence: float = 0.0
    # Human-provenance guard (P0-2): True when a human already confirmed
    # this crop's class. ``_should_classify`` must never let the worker
    # reclassify a human-validated crop regardless of class_source.
    class_validated: bool = False
    # test_holdout guard (P0-3): True when this crop is frozen as
    # evaluation ground truth. Scoped to CLASS fields only — region
    # detection/writes must stay unconditional (test_holdout protects
    # class-label ground truth, not region state), so this only feeds
    # ``_should_classify``, never ``_build_pending_query`` (which would
    # also starve holdout crops of region detection).
    test_holdout: bool = False
    # Per-item verification choice (``vlm`` / ``none``) stamped by an assist run that
    # re-queued the item, the run's id (provenance), and the project policy's choice.
    region_run_verify: str | None = None
    region_run_id: str | None = None
    policy_verify: str = 'vlm'
    # The photo's wire id (its derived files are keyed by it).
    image_id: str = ''
    # The object's crop (the derived file's bytes), read lazily so we don't load pictures we'd skip.
    crop_jpeg: bytes | None = None
    # The cuts inside the object, made on first use (``region_cuts.cuts_of``).
    cuts: ItemCuts | None = None
    # Two-stage pipeline state — Stage A (primary/secondary/OCR-det)
    # writes these, Stage B (VLM verify) consumes them.
    # every selected candidate for this item (select_region_candidates
    # output, wrapped as TaskBoxInput -- box_id set only when read back
    # from an existing pending_verification box). Drives the multi-box
    # VLM overlay + verdicts_to_boxes write path. The singular
    # candidate_* fields above stay populated with candidates[0] (best
    # candidate) for the no-VLM-configured fallback (accept_without_vlm)
    # and the region-embedding stage, which are still single-box.
    candidates: list[TaskBoxInput] = field(default_factory=list)
    # The item's stored machine boxes (``region_boxes``), read with the task. Path 1
    # (pending_verification) builds its VLM candidates from the ``proposed`` ones; a
    # re-verification writes back the ones it did not judge (``bulk_writer._final_boxes``).
    stored_boxes: list[RegionBox] = field(default_factory=list)
    # The item's ``region_revision`` and ``box_seq`` when it was read, for logging: the write plans
    # ids and bumps the sequences under the item lock (``prepare_region_write``).
    region_revision: int = 0
    region_box_seq: int = 0
    # This pass's own box list (ids not final) and the status to fall back to when it is empty.
    # ``None``: this write does not touch the box list (e.g. ``unreadable_crop_update``). Set by
    # ``pipeline._box_list_doc`` and ``region_text_stage.accept_without_vlm``; the writer replaces
    # the item's machine boxes with it, keeping ids by overlap, and derives the final status.
    pending_boxes: list[RegionBox] | None = None
    pending_empty_status: RegionStatus | None = None
    # True only for Path 1 (``stage_a.py``'s pending-verification branch, re-verifying stored
    # ``proposed`` boxes): the writer keeps the stored boxes the pass did not judge, and the VLM's
    # ``region_visible=False`` resolves the re-verified boxes as ``rejected`` (keeping their ids)
    # instead of the fresh-detection "no box, ``no_region_visible``" (B1).
    reverify: bool = False
    # A FORCED final status that must win over whatever
    # ``derive_status(merged_boxes)`` would otherwise compute -- only
    # ``accept_without_vlm``'s sanity-gate-reject branch uses this
    # (``detection_failed`` is not part of ``derive_status``'s box-state
    # vocabulary). ``None`` means "derive it from pending_empty_status".
    pending_status: RegionStatus | None = None
    # Per-box embeddings this pass computed (``region_embed_stage``), keyed
    # by the box's id in ``pending_boxes`` (a placeholder for a fresh box;
    # the writer maps them onto the ids the write gives the boxes).
    box_vectors: dict[str, list[float]] = field(default_factory=dict)
    # The same boxes' sharpness and dark and bright shares (``region_embed_stage``), keyed alike; a box the
    # engine counted no pixel in has no entry.
    box_quality: dict[str, BoxQuality] = field(default_factory=dict)
    # Detection trace — list of "<detector>:<tag>" strings the task
    # accumulates as it moves through the cascade, serialized as
    # ``region_detector_chain`` on every write that produces a
    # region bbox.
    detection_trace: list[str] = field(default_factory=list)
    # The class and assist answers of a combined VLM call, written as ``class_opinions`` and
    # ``assist_answers`` rows with the pass's other results; ``assist_meta`` names the run behind
    # the assist row (its analyser).
    opinion_row: dict[str, Any] | None = None
    assist_row: dict[str, Any] | None = None
    assist_meta: RunMeta | None = None
    # Item-text OCR: every line read on the item crop this pass (None =
    # not read / read failed), and the item-text fields layered onto
    # whatever region write this pass produces.
    item_ocr_lines: list[OcrLine] | None = None
    item_text_update: dict[str, Any] = field(default_factory=dict)
    # Final outcome to write back. Empty dict means "no update for this crop".
    update_doc: dict[str, Any] = field(default_factory=dict)
    # Which project this item belongs to (projects_plan.md §5.1). Every
    # downstream call for this task -- frame engine/segmenter/VLM config reads,
    # record-store reads/writes -- must run inside ``with
    # bind_project(task.project):`` so it resolves this item's own
    # project, not whatever project a sibling task on another consumer
    # happens to be processing. The producer always stamps it; a task
    # without one is a bug and :func:`bind_task_project` refuses it.
    project: Any = None
    # True once a VLM call actually ran
    # for this task this pass (visibility gate or combined class+region
    # -- see runner.py's call sites; the separate per-crop
    # verify_region cascade no longer exists). The bulk writer
    # only stamps ``vlm_prompt_pack`` on a write when this is
    # True, so a deployment with no VLM configured (or a write path that
    # skipped the VLM, e.g. the high-confidence segmenter auto-skip) never
    # gets a stamp implying a VLM ran.
    vlm_called: bool = False
    # Who answered: the identity of the runtime whose VLM this task's
    # call went to, stamped as `vlm_endpoint` / `vlm_model` on the write.
    # Per TASK, not read from the store at write time: a swap between the
    # call and the flush must not relabel an answer.
    vlm_identity: VlmIdentity | None = None

    def photo(self) -> DerivedPhoto:
        """The photo for a derived-file request, named and read by its key."""
        return DerivedPhoto(self.image_id, self.storage_key, storage_key=self.storage_key)

    def mark_vlm_called(self, identity: VlmIdentity | None) -> None:
        """A VLM round trip happened for this task (whatever the verdict):
        any write it produces this pass is stamped with the pack and with
        WHO answered."""
        self.vlm_called = True
        self.vlm_identity = identity


def bind_task_project(task: _ItemTask) -> None:
    """Bind ``task``'s project for the rest of the calling consumer task.

    Each pipeline consumer is its own asyncio task, so its contextvars
    binding is private to it; rebinding on every dequeue means per-item
    work always resolves the item's own project.
    """
    from src.config.project_context import set_bound_project

    if task.project is None:
        msg = f'item task {task.crop_id!r} has no project'
        raise ValueError(msg)
    set_bound_project(task.project)


def tasks_by_project(tasks: Sequence[_ItemTask]) -> list[tuple[ProjectRecord, list[_ItemTask]]]:
    """``tasks`` grouped by their own project, for work done bound to one project at a time
    (projects_plan.md §5.1). A task without a project is a producer bug and raises."""
    groups: dict[str, tuple[ProjectRecord, list[_ItemTask]]] = {}
    for t in tasks:
        if t.project is None:
            msg = f'item task {t.crop_id!r} has no project'
            raise ValueError(msg)
        groups.setdefault(t.project.slug, (t.project, []))[1].append(t)
    return list(groups.values())


async def bound_class_catalog() -> tuple[list[str], dict[str, int]]:
    """The bound project's VLM class catalog: the non-deprecated class
    names (the list sent in the prompt; a reply's ``class_id`` indexes it)
    and ``name -> registry class_id``.

    Resolved per call from the bound project's registry document (a snapshot
    cached per project and checked by version), never from a process-wide list:
    items of different projects must be classified against their own registry.
    An unreadable registry yields an empty catalog, which
    every caller already treats as "do not classify".
    """
    from sqlalchemy.exc import SQLAlchemyError

    from src.db.repos.classes import ClassRegistryError
    from src.services.classes.registry import get_class_registry

    try:
        registry = await get_class_registry().snapshot()
    except (ClassRegistryError, SQLAlchemyError) as exc:
        logger.warning('class_registry_load_failed', error=str(exc))
        return [], {}
    from src.services.curation.region_class import item_classes

    # The region class only ever labels sub-boxes, never a whole item.
    active = item_classes(registry.classes)
    return [c.class_name for c in active], {c.class_name: int(c.class_id) for c in active}


# =============================================================================
# Crop IO
# =============================================================================


def unreadable_crop_update(task: _ItemTask) -> dict[str, Any]:
    """Region update for an item whose source image could not be read.

    ``detection_failed`` (retryable via the requeue tooling), never
    ``no_region_box``: nothing was looked at, so recording "no region
    found" would be a false verdict -- a missing mount once turned every
    item in a batch into one.
    """
    return {
        'region_status': RegionStatus.DETECTION_FAILED,
        'region_reason': 'image_unavailable',
        'region_detector_chain': [*task.detection_trace, 'worker:image_unavailable'],
    }


_OUTCOME_KEYS = {
    'status': 'region_status',
    'reason': 'region_reason',
    'verified': 'region_verified',
    'verified_at': 'region_verified_at',
    'verifier': 'region_verifier',
    'verifier_version': 'region_verifier_version',
    'auto_confirmed': 'region_auto_confirmed',
    'visible': 'region_visible',
    'skip_verify': 'region_skip_verify',
    'gate_skip': 'region_gate_skip',
    'detector_chain': 'region_detector_chain',
    'count': 'region_count',
}


def region_outcome(doc: dict[str, Any]) -> dict[str, Any]:
    """The item-level outcome a stage left in ``doc`` (keyed by the ``region_*`` names), under plain
    names: only the keys the stage set."""
    return {name: doc[key] for name, key in _OUTCOME_KEYS.items() if key in doc}


def stamp_outcome(doc: dict[str, Any], *, status: str, count: int) -> None:
    """Put the final status and accepted count (known only after the boxes are planned) into ``doc``,
    where the event publisher reads them."""
    doc['region_status'] = status
    doc['region_count'] = count


def vlm_unavailable_update(task: _ItemTask) -> dict[str, Any]:
    """Region update for an item a run asked to verify with the VLM when none is
    available: ``detection_failed``, never an unverified accept."""
    return {
        'region_status': RegionStatus.DETECTION_FAILED,
        'region_reason': 'vlm_unavailable',
        'region_detector_chain': [*task.detection_trace, 'worker:vlm_unavailable'],
    }


async def _crop_jpeg_for_task(task: _ItemTask) -> bytes | None:
    """The object's crop: the bytes of its derived file (the engine writes it on a miss).

    ``None`` when the photo, the file or the photo's wire id is missing, so the item is written
    as unreadable. A busy engine raises
    :class:`~src.services.curation.derived_files.DerivedBusyError`: the item is retried later.
    """
    if not task.image_id:
        return None
    photo = task.photo()
    try:
        key = await crop_store_key(
            photo, task.item_bbox_norm, max_side=get_curation_config().crop_max_side
        )
        return await asyncio.to_thread(derived_bytes, key)
    except (FileNotFoundError, DerivedRenderError, ValueError, OSError) as exc:
        logger.warning('item_crop_unreadable', crop_id=task.crop_id, error=str(exc))
        return None


async def _is_secondary_shape(task: _ItemTask) -> bool:
    """True if the crop's class belongs to a secondary-shape group.

    Groups come from the active profile's ``secondary_shape_groups``
    (the profile's ``secondary_shape_groups``), which must match the
    class registry's ``group`` values. A profile with no groups routes
    nothing to the secondary-shape path.

    ``task.group`` came from a ``group`` field on the item doc that
    nothing ever writes or maps -- it was always empty, so this always
    fell through to the name-suffix heuristic below. Resolve the group
    from the class registry (the actual source of truth for
    ``class_name -> group``) instead.
    """
    groups = region_profile().secondary_shape_groups
    if not groups:
        return False
    group = await _class_group(task.class_name)
    if group:
        return group in groups
    # No registry entry for this class_name (e.g. a stale/renamed class,
    # or a deployment that hasn't backfilled `group` yet). No fallback:
    # a group-less item is simply not routed to the secondary-shape path.
    return False


async def _class_group(class_name: str) -> str | None:
    """``class_name -> group`` via the class registry, or ``None`` if the
    class isn't registered."""
    from src.services.classes.registry import get_class_registry

    if not class_name:
        return None
    for entry in (await get_class_registry().snapshot()).classes:
        if entry.class_name == class_name:
            return entry.group or None
    return None


# =============================================================================
# GPU claim pause helper
# =============================================================================


async def _wait_while_gpu_claimed(*, sleep_s: float = 10.0) -> None:
    """Block while a train, probe or bake-off job holds cards or a model swap is running.

    The arbiter tick records the claim in ``deployment_settings('vlm_paused_for_training')``;
    the secondary segmenter and the VLM sit on GPUs the run needs, so the worker idles until it
    clears. Re-checks every ``sleep_s`` seconds.
    """
    first = True
    while await vlm_paused():
        if first:
            logger.info('gpu_claim_present_pausing')
            first = False
        await asyncio.sleep(sleep_s)
    if not first:
        logger.info('gpu_claim_cleared_resuming')
