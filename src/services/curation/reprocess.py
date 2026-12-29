"""Unified reprocess: one function, one lock rule, on the record.

Re-running something on an item or photo used to be three tools (a region
requeue, a ``clear_detection`` wipe, a retry of ``detection_failed``). This
module is the single entry point; the scopes are:

=========  =======  ==========================================================
scope      unit     what it regenerates
=========  =======  ==========================================================
detect     image    the detectors' objects (``reprocess_detect``): earlier detections go,
                    new ones are attached, a person's claims find their subject again
pose       image    the people of the pose model, with their key points (``reprocess_box_models``):
                    only the photos whose ``pose`` ledger row waits
obb        image    the boxes of the rotated-box model, with their corners (``reprocess_box_models``):
                    the photos whose ``obb`` ledger row waits, or that have none
open_vocab image    objects from the active open-vocabulary prompt set run on
                    the whole image (``reprocess_open_vocab``)
region     item     machine region boxes (``reprocess_region``): the result goes back to pending
vlm        item     the VLM's class answer (``reprocess_vlm``)
embed      image    PE crop / frame / region vectors (``reprocess_embed``)
=========  =======  ==========================================================

A run never overrides a person: claims decide what is kept, and the locked predicates
(:mod:`~src.db.queries.rerun_locks`) only select the items a scope leaves out of its counts
(``locked_skipped``). Targets are exactly one of explicit ``crop_ids``, explicit ``image_ids`` or a
``filter`` (:mod:`~src.services.curation.reprocess_targets`).

:func:`plan_reprocess` is read-only and returns the per-scope counts a dry run serves.
:func:`apply_reprocess` plans, then executes: ``region`` and ``vlm`` are done in the call;
``detect`` / ``open_vocab`` / ``embed`` run in the call for a few photos and as a queued
``reprocess`` job (:mod:`~src.services.curation.reprocess_job`) above ``OP_REPROCESS_SYNC_MAX``.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from src.config.project_context import current_project_id
from src.db.repos.item_records import load_item_records
from src.db.repos.selection_reads import selection_crop_ids
from src.db.session import async_session_factory, project_tx
from src.domain.staged_analysis import is_analysis_scope
from src.services.curation import project_features, reprocess_job
from src.services.curation.dataset_import.limits import reprocess_sync_max
from src.services.curation.item_selection import (
    MAX_SELECTION_SCAN,
    ItemSelection,
    SelectionError,
    resolve_selection,
)
from src.services.curation.reprocess_analysis import (
    count_pending,
    refuse_off_scopes,
    require_library_for,
)
from src.services.curation.reprocess_embed_spec import EmbedSpec, plan_embed_counts
from src.services.curation.reprocess_images import IMAGE_SCOPES, process_images
from src.services.curation.reprocess_models import (
    ReprocessJobInfo,
    ReprocessRequest,
    ReprocessResponse,
    ReprocessScope,
    ReprocessScopeResult,
    ReprocessTargets,
)
from src.services.curation.reprocess_open_vocab import plan_open_vocab_scope
from src.services.curation.reprocess_region import (
    apply_region_filter,
    apply_region_keys,
    plan_region_filter,
    plan_region_keys,
)
from src.services.curation.reprocess_targets import (
    ReprocessTargetsError,
    has_image_selector,
    item_base_where,
    item_keys_for_crop_ids,
    item_keys_on_photos,
    photos_for_filter,
    photos_for_image_ids,
    photos_for_item_keys,
    region_only_fields,
    validate_targets,
)
from src.services.curation.reprocess_vlm import apply_vlm, keys_where, plan_vlm
from src.services.curation.stage_model import ModelStage, stage_model_installed
from src.services.curation.wire import serialize_records
from src.services.jobs import status as job_status


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter import FilterSql
    from src.db.repos.rerun_reads import StoredPhoto
    from src.services.curation.ingest import CurationIngestService


# Execution order: detection first, derived vectors last, so an embed pass
# sees the items a detect pass just wrote.
_ORDER: tuple[ReprocessScope, ...] = (
    'detect', 'pose', 'obb', 'classify', 'open_vocab', 'region', 'vlm', 'embed', 'faces', 'expressions', 'ocr',
    'signals', 'focus',
)  # fmt: skip

ServiceFactory = Callable[[], Awaitable['CurationIngestService']]


@dataclass
class ReprocessPlan:
    kind: str
    results: list[ReprocessScopeResult]
    photos: list[StoredPhoto] = field(default_factory=list)
    """Resolved photos for the image-unit scopes (empty if none requested)."""
    not_found_crops: int = 0
    embed: EmbedSpec | None = None
    """What the ``embed`` scope covers; set when that scope was requested."""
    item_request: ReprocessRequest | None = None
    item_kind: str = ''
    """The targets the item-unit scopes (region, vlm) run on. A capped filter
    (``limit`` / ``sample``) is resolved to its crop ids once here, so the
    dry-run counts and the apply act on the same items."""

    @property
    def image_ids(self) -> list[str]:
        return [p.image_id for p in self.photos]


def _ordered(scopes: list[ReprocessScope]) -> list[ReprocessScope]:
    return [s for s in _ORDER if s in scopes]


async def _capped_crop_ids(targets: ReprocessTargets) -> list[str]:
    """The crop ids a capped filter (``limit``, ``sample``) selects, resolved once."""
    assert targets.filter is not None
    selection = ItemSelection(
        filter=targets.filter,
        limit=targets.limit,
        sample=targets.sample,
        seed=targets.seed,
        include_test=True,
        include_excluded=True,
    )
    try:
        async with async_session_factory()() as session:
            return await resolve_selection(session, current_project_id(), selection)
    except SelectionError as exc:
        raise ReprocessTargetsError(str(exc)) from exc


async def _filter_crop_ids(f: ReprocessTargets) -> list[str]:
    """Every crop id an uncapped filter selects (the ``embed`` scope names its items), refused above
    :data:`MAX_SELECTION_SCAN`."""
    assert f.filter is not None
    where = await item_base_where(f.filter)
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        ids = await selection_crop_ids(session, project, where, limit=MAX_SELECTION_SCAN + 1)
    if len(ids) > MAX_SELECTION_SCAN:
        raise ReprocessTargetsError(
            f'the filter selects more than {MAX_SELECTION_SCAN} items; narrow it or set a limit'
        )
    return ids


async def resolve_images(
    request: ReprocessRequest, kind: str, *, with_items: bool
) -> tuple[list[StoredPhoto], int, list[str] | None]:
    """The photos the image-unit scopes run on, deduplicated in a stable order, how many requested
    crop ids named no item, and the crop ids the targets name (``None`` when the targets were whole
    photos; ``with_items`` asks a filter for its item ids, which the ``embed`` scope needs)."""
    targets = request.targets
    if kind == 'image_ids':
        return await photos_for_image_ids(targets.image_ids or []), 0, None
    if kind == 'crop_ids':
        wanted = list(dict.fromkeys(targets.crop_ids or []))
        found = await item_keys_for_crop_ids(wanted)
        photos = await photos_for_item_keys(sorted(found.values()))
        return photos, len(wanted) - len(found), list(found)
    assert targets.filter is not None
    if has_image_selector(targets.filter):
        return await photos_for_filter(targets.filter, limit=targets.limit), 0, None
    if targets.limit is not None:
        crops = await _capped_crop_ids(targets)
        found = await item_keys_for_crop_ids(crops)
        return await photos_for_item_keys(sorted(found.values())), 0, list(found)
    photos = await photos_for_filter(targets.filter)
    return photos, 0, await _filter_crop_ids(targets) if with_items else None


async def _item_keys(request: ReprocessRequest, kind: str) -> tuple[list[int], int]:
    """The explicit items an item-unit scope runs on and how many named crop ids were not found."""
    targets = request.targets
    if kind == 'crop_ids':
        wanted = list(dict.fromkeys(targets.crop_ids or []))
        found = await item_keys_for_crop_ids(wanted)
        return sorted(found.values()), len(wanted) - len(found)
    assert kind == 'image_ids'
    photos = await photos_for_image_ids(targets.image_ids or [])
    return await item_keys_on_photos([p.photo_key for p in photos]), 0


async def _item_where(request: ReprocessRequest, kind: str) -> tuple[FilterSql, int]:
    """The items an item-unit scope runs on as SQL over ``item_state s``, and the not-found count."""
    if kind == 'filter':
        assert request.targets.filter is not None
        return await item_base_where(request.targets.filter), 0
    keys, nf = await _item_keys(request, kind)
    return keys_where(keys), nf


async def _item_targets(request: ReprocessRequest, kind: str) -> tuple[ReprocessRequest, str]:
    """The request the item-unit scopes plan and apply: a capped filter becomes the explicit crop
    ids it selects."""
    targets = request.targets
    if kind != 'filter' or targets.limit is None:
        return request, kind
    capped = await _capped_crop_ids(targets)
    return request.model_copy(update={'targets': ReprocessTargets(crop_ids=capped)}), 'crop_ids'


async def _plan_region(
    request: ReprocessRequest, kind: str
) -> tuple[ReprocessScopeResult, list[int]]:
    """``(result, the item keys whose region set is open, for explicit targets)``."""
    targets = request.targets
    if kind == 'filter':
        assert targets.filter is not None
        return await plan_region_filter(targets.filter, request.region_mode), []
    keys, nf = await _item_keys(request, kind)
    return await plan_region_keys(keys, not_found=nf)


async def _plan_images(
    scope: ReprocessScope,
    photos: list[StoredPhoto],
    kind: str,
    nf: int,
    embed: EmbedSpec | None,
    asked: int,
) -> ReprocessScopeResult:
    result = ReprocessScopeResult(scope=scope, selected=len(photos), not_found=nf)
    if kind == 'image_ids':
        result.not_found = asked - len(photos)
    if scope == 'open_vocab':
        return await plan_open_vocab_scope(photos, result.not_found)
    if scope == 'embed' and embed is not None and photos:
        result.detail = {**await plan_embed_counts(photos, embed)}
    if is_analysis_scope(scope):
        result.detail = {'pending': await count_pending(scope, photos)}
    return result


async def items_as_written(item_keys: list[int]) -> list[dict[str, Any]]:
    """The wire items of ``item_keys`` as the record holds them now (the post-write view the
    single-target routes return)."""
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        return serialize_records(
            await load_item_records(session, item_keys),
            probe_floor=await project_features.probe_floor(),
        )


_STAGE_MODELS: Final[tuple[tuple[ModelStage, str], ...]] = (
    ('pose', 'pose'),
    ('obb', 'rotated-box'),
    ('classify', 'classification'),
)


async def refuse_missing_models(scopes: Sequence[str]) -> None:
    """Refuse the scopes of a stage whose model loads on first use and is not installed.

    Raises:
        ReprocessTargetsError: naming the first such model.
    """
    for stage, words in _STAGE_MODELS:
        if stage in scopes and not await stage_model_installed(stage):
            raise ReprocessTargetsError(f'the {words} model is not installed')


async def plan_reprocess(request: ReprocessRequest) -> ReprocessPlan:
    """Read-only: resolve the targets and count, per scope, what is
    selected and what the lock rule skips. Raises
    :class:`~...reprocess_targets.ReprocessTargetsError` for malformed
    targets."""
    kind = validate_targets(request.targets)
    scopes = _ordered(request.scopes)
    flt = request.targets.filter
    if flt is not None:
        if has_image_selector(flt):
            if any(s in ('region', 'vlm') for s in scopes):
                raise ReprocessTargetsError(
                    'all_images / open_vocab_status / analysis_pending / analysis_skipped / analysis_absent '
                    'select images; '
                    'region and vlm work on items'
                )
            if flt != type(flt)(
                all_images=flt.all_images,
                open_vocab_status=flt.open_vocab_status,
                analysis_pending=flt.analysis_pending,
                analysis_skipped=flt.analysis_skipped,
                analysis_absent=flt.analysis_absent,
            ):
                raise ReprocessTargetsError(
                    'all_images / open_vocab_status / analysis_pending / analysis_skipped / analysis_absent cannot be '
                    'combined with the '
                    'item selectors'
                )
        elif region_only_fields(flt) and any(s != 'region' for s in scopes):
            raise ReprocessTargetsError(
                f'{", ".join(region_only_fields(flt))} select region results: '
                'they only combine with the region scope'
            )
    plan = ReprocessPlan(kind=kind, results=[])
    await require_library_for(scopes)
    await refuse_off_scopes(scopes)
    await refuse_missing_models(scopes)
    if any(s in IMAGE_SCOPES for s in scopes):
        plan.photos, plan.not_found_crops, crop_ids = await resolve_images(
            request, kind, with_items='embed' in scopes
        )
        if 'embed' in scopes:
            plan.embed = EmbedSpec.build(request.embed, crop_ids)
        if (
            'detect' in scopes
            and len(plan.photos) > reprocess_sync_max()
            and ('region' in scopes or 'vlm' in scopes)
        ):
            # Above the sync limit detect runs in a background job while
            # region and vlm flip immediately, which would reorder them
            # ahead of the detect they are documented to follow.
            raise ReprocessTargetsError(
                f'detect over more than {reprocess_sync_max()} images runs as a background '
                'job; run region and vlm as a separate request once it finishes'
            )
    plan.item_request, plan.item_kind = request, kind
    if any(s in ('region', 'vlm') for s in scopes):
        plan.item_request, plan.item_kind = await _item_targets(request, kind)
    asked = len(dict.fromkeys(request.targets.image_ids or []))
    for scope in scopes:
        if scope == 'region':
            plan.results.append((await _plan_region(plan.item_request, plan.item_kind))[0])
        elif scope == 'vlm':
            where, nf = await _item_where(plan.item_request, plan.item_kind)
            plan.results.append(await plan_vlm(where, not_found=nf))
        else:
            plan.results.append(
                await _plan_images(
                    scope, plan.photos, kind, plan.not_found_crops, plan.embed, asked
                )
            )
    return plan


async def _run_image_scopes(
    plan: ReprocessPlan,
    request: ReprocessRequest,
    scopes: list[ReprocessScope],
    by_scope: dict[ReprocessScope, ReprocessScopeResult],
    service_factory: ServiceFactory | None,
    session: AsyncSession | None,
) -> ReprocessJobInfo | None:
    """Run (or queue) the image-unit scopes. Returns the queued job, ``None`` after a run in the
    call."""
    if len(plan.photos) > reprocess_sync_max():
        if session is None:
            raise ReprocessTargetsError('a reprocess job needs a database session')
        project = current_project_id()
        queued = await reprocess_job.start(
            session,
            project,
            request=request.model_dump(),
            scopes=scopes,
            image_ids=plan.image_ids,
            embed=plan.embed,
        )
        return reprocess_job.job_info(await job_status.get_job(session, queued.id, project=project))
    if service_factory is None:
        raise ReprocessTargetsError('detect and embed need an ingest service')
    service = await service_factory()
    done, _ = await process_images(
        service, scopes=scopes, image_ids=plan.image_ids, embed=plan.embed
    )
    for res in done:
        target = by_scope[res.scope]
        target.queued, target.failed, target.not_found = res.queued, res.failed, res.not_found
        target.detail, target.locked_skipped = res.detail, res.locked_skipped
    return None


async def apply_reprocess(
    request: ReprocessRequest,
    *,
    service_factory: ServiceFactory | None = None,
    session: AsyncSession | None = None,
) -> ReprocessResponse:
    """Plan, then (unless ``dry_run``) execute. ``service_factory`` builds
    the ingest service the image-unit scopes need; it is only awaited when
    one of those scopes runs. ``session`` is the request's database session: a
    run over more than ``OP_REPROCESS_SYNC_MAX`` images is queued as a ``reprocess``
    job through it (409 ``job_busy`` while one is active)."""
    plan = await plan_reprocess(request)
    if request.dry_run:
        return ReprocessResponse(dry_run=True, scopes=plan.results)
    by_scope = {r.scope: r for r in plan.results}
    item_request = plan.item_request or request
    item_kind = plan.item_kind or plan.kind
    open_keys: list[int] = []
    if 'region' in by_scope and item_kind != 'filter':
        open_keys = (await _plan_region(item_request, item_kind))[1]

    image_scopes = [s for s in _ORDER if s in by_scope and s in IMAGE_SCOPES]
    job = None
    if image_scopes and plan.photos:
        job = await _run_image_scopes(
            plan, request, image_scopes, by_scope, service_factory, session
        )

    if 'region' in by_scope:
        if item_kind == 'filter':
            assert request.targets.filter is not None
            by_scope['region'].queued = await apply_region_filter(
                request.targets.filter, request.region_mode
            )
        else:
            by_scope['region'].queued = await apply_region_keys(open_keys, request.region_mode)
    if 'vlm' in by_scope:
        where, _nf = await _item_where(item_request, item_kind)
        by_scope['vlm'].queued = await apply_vlm(where)
    return ReprocessResponse(dry_run=False, scopes=plan.results, job=job)


__all__ = [
    'ReprocessPlan',
    'apply_reprocess',
    'items_as_written',
    'plan_reprocess',
    'resolve_images',
]
