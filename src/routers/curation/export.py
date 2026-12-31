"""Curation export endpoints — split out of pipeline.py for the file-size gate.

Backs ``POST {prefix}/export/yolo`` with the generic
:class:`~src.services.curation.export.GenericYoloExportService` and lists
every materialized dataset (multi-class and single-class) for the train
page. The narrowed single-class export lives in
:mod:`src.routers.curation.export_single_class`.
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict
from typing import TYPE_CHECKING, Annotated, Any, Literal

from fastapi import Depends, HTTPException, Query, Response
from pydantic import BaseModel, Field

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.core.store_response import content_disposition, store_response
from src.db.queries.item_filter import FilterNotMovedError
from src.domain.stored_file import StoredFile
from src.routers._errors import server_error
from src.routers._read_only import READ_ONLY_POST
from src.routers.curation._api_error import api_error
from src.routers.curation._common import logger, router
from src.routers.curation._export_models import ExportYoloRequest
from src.routers.curation._server_settings_dep import ServerSettingsDep
from src.routers.curation.near_dup_gate import require_near_dup_fresh
from src.services.classes.registry import get_class_registry
from src.services.curation.export import GenericYoloExportService, resolve_current_export_dir
from src.services.curation.export_current import ArtifactMissingError, current_artifact_key
from src.services.curation.export_datasets import (
    MULTI_CLASS_DATASET_KIND,
    SINGLE_CLASS_DATASET_KIND,
    read_manifest,
    scan_export_datasets,
)
from src.services.curation.export_models import REGISTRY_ARTIFACT_CONTENT_TYPES
from src.services.curation.export_readiness import (
    NothingToExportError,
    export_readiness_now,
    images_not_copied_warning,
)
from src.services.curation.export_source import DbExportSource
from src.services.curation.export_support import ExportNameTakenError
from src.services.curation.location_policy_store import get_location_policy
from src.services.curation.training_set import UnknownDetectorError
from src.services.near_duplicates.collapse import NoCurrentRunError


if TYPE_CHECKING:
    from pathlib import Path


def _resolve_current_export_dir() -> Path:
    """Thin wrapper so tests can patch this module's call site."""
    return resolve_current_export_dir()


class ExportSkippedItems(BaseModel):
    """Validated items scrolled off the index but left out of the export,
    by reason."""

    no_image_id: int = Field(
        default=0, description='Had a usable box + class but no image_id to group on.'
    )
    no_usable_box_or_class: int = Field(
        default=0, description='Missing an item id, a usable box, or a class id.'
    )


class ExportYoloResponse(BaseModel):
    """``POST /export/yolo``: the finished export's counts and integrity envelope."""

    status: Literal['success']
    export_name: str = Field(description="The version folder's name; the export is named by it.")
    version_tag: str
    dataset_sha: str
    image_count: int
    object_count: int
    split_counts: ExportSplitCounts
    class_count: int
    classes_with_objects: int
    split_object_counts: ExportSplitCounts
    require_fully_labeled_images: bool
    unlabeled_items_on_exported_images: int
    images_with_unlabeled_items: int
    images_dropped_not_fully_labeled: int
    skipped_items: ExportSkippedItems
    images_not_copied: int = Field(
        description='Images left out because their picture could not be found or copied (0 when '
        'all are there). An export that left any out is not made the current one.'
    )
    warning: str | None = Field(
        description='The served words of what was left out and what to do; null otherwise.'
    )
    collapse_near_duplicates: bool
    started_at: str | None
    finished_at: str | None


class ExportYoloPreviewResponse(BaseModel):
    """``POST /export/yolo/preview``: what the export would write, nothing written."""

    image_count: int = Field(description='Images with objects that would be exported.')
    object_count: int = Field(description='Label lines (objects) that would be exported.')
    images_dropped_not_fully_labeled: int = Field(
        description='Images left out by require_fully_labeled_images (0 when it is off).'
    )
    images_with_unlabeled_items: int
    unlabeled_items_on_exported_images: int
    warning: str | None = Field(
        description='The served reason to think twice (nothing, or mostly nothing, would be '
        'exported); null otherwise.'
    )


@router.post(
    '/export/yolo/preview',
    response_model=ExportYoloPreviewResponse,
    openapi_extra=READ_ONLY_POST,
    dependencies=[Depends(require_near_dup_fresh)],
)
async def preview_export_yolo(
    payload: ExportYoloRequest, session: DbSessionDep
) -> ExportYoloPreviewResponse:
    """Count what ``POST /export/yolo`` would export with the same body, without writing.

    Same selection as the export: the partial-frame policy (``require_fully_labeled_images``),
    near-duplicate collapse, the image cap and the item filter. An empty result is a ``200``
    with zeros and a ``warning``; ``export_name`` and ``version_tag`` are ignored.
    """
    service = GenericYoloExportService(
        DbExportSource(session, current_project_id()), location_policy=get_location_policy
    )
    try:
        preview = await service.preview_dataset(
            seed=payload.seed,
            max_images=payload.max_images,
            collapse_near_duplicates=payload.collapse_near_duplicates,
            require_fully_labeled_images=payload.require_fully_labeled_images,
            item_filter=payload.item_filter,
            excluded_detectors=payload.excluded_detectors,
        )
    except FilterNotMovedError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except UnknownDetectorError as exc:
        raise api_error(422, 'invalid_request', str(exc), valid_ids=exc.valid_ids) from exc
    except NoCurrentRunError as exc:
        raise HTTPException(status_code=409, detail=f'near_dup_no_run: {exc}') from exc
    except Exception as exc:
        logger.error('export_preview_failed', error=str(exc))
        raise server_error(500, 'export preview failed', exc) from exc
    return ExportYoloPreviewResponse(**asdict(preview))


@router.post(
    '/export/yolo',
    response_model=ExportYoloResponse,
    # The registry lookup is wanted for its fail-closed refusal of an unbound project, not for its value.
    dependencies=[Depends(require_near_dup_fresh), Depends(get_class_registry)],
)
async def export_yolo(
    payload: ExportYoloRequest,
    session: DbSessionDep,
    server: ServerSettingsDep,
) -> dict[str, Any]:
    """Kick off a YOLO export job.

    Backed by :class:`GenericYoloExportService` — a multi-class YOLO
    detection dataset export, one image + one label file per source image,
    with a deterministic per-image split and a reproducibility manifest.
    Synchronous; the response includes the export dir + counts
    (``image_count`` / ``split_counts`` are images, ``object_count`` /
    ``split_object_counts`` are label lines). ``422`` (``nothing to export:
    <reason>``) when no image is exportable; nothing is written then.
    """
    service = GenericYoloExportService(
        DbExportSource(session, current_project_id()),
        location_policy=get_location_policy,
        keep_last=server.exports.keep_last,
    )
    try:
        result = await service.export_dataset(
            export_name=payload.export_name,
            version_tag=payload.version_tag,
            seed=payload.seed,
            max_images=payload.max_images,
            collapse_near_duplicates=payload.collapse_near_duplicates,
            require_fully_labeled_images=payload.require_fully_labeled_images,
            split_mode=payload.split_mode,
            include_negative_frames=payload.include_negative_frames,
            item_filter=payload.item_filter,
            excluded_detectors=payload.excluded_detectors,
        )
    except FilterNotMovedError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except UnknownDetectorError as exc:
        raise api_error(422, 'invalid_request', str(exc), valid_ids=exc.valid_ids) from exc
    except ExportNameTakenError as exc:
        raise api_error(409, 'export_name_taken', str(exc)) from exc
    except NothingToExportError as exc:
        # Nothing exportable is the caller's data state, not a server
        # fault; nothing was written and `current` still points at the
        # previous export.
        logger.warning('export_refused_empty', reason=str(exc))
        raise HTTPException(status_code=422, detail=f'nothing to export: {exc}') from exc
    except NoCurrentRunError as exc:
        logger.warning('export_refused_no_near_dup_run', reason=str(exc))
        raise HTTPException(status_code=409, detail=f'near_dup_no_run: {exc}') from exc
    except Exception as exc:
        logger.error('export_failed', error=str(exc))
        raise server_error(500, 'export failed', exc) from exc
    return {
        'status': 'success',
        'export_name': result.export_name,
        'version_tag': result.version_tag,
        'dataset_sha': result.dataset_sha,
        'image_count': result.image_count,
        'object_count': result.object_count,
        'split_counts': result.split_counts.to_dict(),
        'class_count': result.class_count,
        'classes_with_objects': result.classes_with_objects,
        'split_object_counts': result.split_object_counts.to_dict(),
        'require_fully_labeled_images': payload.require_fully_labeled_images,
        'unlabeled_items_on_exported_images': result.unlabeled_items_on_exported_images,
        'images_with_unlabeled_items': result.images_with_unlabeled_items,
        'images_dropped_not_fully_labeled': result.images_dropped_not_fully_labeled,
        'skipped_items': ExportSkippedItems(**result.skipped_items),
        'images_not_copied': result.images_not_copied,
        'warning': images_not_copied_warning(result.images_not_copied),
        'collapse_near_duplicates': payload.collapse_near_duplicates,
        'started_at': result.started_at or None,
        'finished_at': result.finished_at or None,
    }


class ExportDatasetRow(BaseModel):
    """One materialized dataset version; manifest-sourced fields are ``null`` when unrecorded."""

    kind: str
    profile_name: str | None
    export_name: str = Field(
        description="The version folder's name; with ``profile_name`` it names the export."
    )
    version_tag: str
    image_count: int | None
    object_count: int | None
    split_counts: dict[str, Any] | None
    dataset_sha: str | None
    exported_at: str | None
    class_count: int | None
    classes_with_objects: int | None
    images_not_copied: int | None = Field(
        description='Images left out because their picture could not be found or copied.'
    )
    is_current: bool


class ExportDatasetList(BaseModel):
    datasets: list[ExportDatasetRow]
    count: int


@router.get('/export/datasets', response_model=ExportDatasetList)
async def list_export_datasets(
    kind: Annotated[
        str | None,
        Query(description=f"'{MULTI_CLASS_DATASET_KIND}' or '{SINGLE_CLASS_DATASET_KIND}'"),
    ] = None,
    profile_name: Annotated[
        str | None, Query(description='Only this single-class export profile.')
    ] = None,
) -> dict[str, Any]:
    """List every materialized dataset version on disk, newest first.

    Lets the train page pick ANY past export (a small sample, a larger
    subset, or the full set) rather than only the latest — the
    prerequisite for retraining / upsizing on the exact same data. Each
    row carries ``kind`` (``yolo`` multi-class / ``single_class``) and
    ``profile_name`` (``null`` for multi-class); ``is_current`` is judged
    against the row's own ``current`` symlink (the multi-class root's, or
    that single-class profile's).
    """
    datasets = await asyncio.to_thread(scan_export_datasets)
    if kind is not None:
        datasets = [d for d in datasets if d['kind'] == kind]
    if profile_name is not None:
        datasets = [d for d in datasets if d['profile_name'] == profile_name]
    datasets.sort(key=lambda x: x.get('exported_at') or '', reverse=True)
    return {'datasets': datasets, 'count': len(datasets)}


class ExportSplitCounts(BaseModel):
    """Counts per split (images or objects — see the field using it)."""

    train: int = 0
    val: int = 0
    test: int = 0


class ExportClassSplitCounts(ExportSplitCounts):
    """One class's object (label-line) counts per split, as recorded in the manifest."""

    class_id: int = Field(description='Registry class id.')
    export_id: int = Field(description='Dense class id written into the label files.')
    class_name: str


class ExportStatusResponse(BaseModel):
    """``GET /export/status``: the last completed multi-class export.

    ``idle`` = no export yet (every other field ``null``); ``unknown`` =
    the ``current`` export exists but its manifest is missing or
    unreadable (only ``export_name`` set); ``success`` = every
    field below read from that export's ``manifest.json``.
    A field the manifest doesn't record (an export written before it
    existed) is ``null``.

    The export has one image file + one label file per source image:
    ``image_count`` / ``split_counts`` count images, ``object_count`` /
    ``split_object_counts`` count objects (label lines), and
    ``class_split_counts`` counts objects per class per split.
    """

    status: Literal['idle', 'unknown', 'success']
    can_export: bool | None = Field(
        default=None,
        description=(
            'Whether ``POST /export/yolo`` would run now (an unfiltered export). ``null`` when '
            'the cohort could not be counted. Covers the pre-scan refusal; a row-level '
            'refusal (no box / unregistered class) can still 422 at export time.'
        ),
    )
    blocking_reasons: list[str] = Field(
        default_factory=list,
        description="Why not, in the words the export route's 422 uses; empty when exportable.",
    )
    n_objects: int | None = Field(
        default=None,
        description=(
            'Objects a new unfiltered export would write with the saved training-set choice, '
            'counted to the cap; not `object_count`, which is the label lines of the last export.'
        ),
    )
    n_objects_capped: bool | None = Field(
        default=None, description='True when `n_objects` stopped at the cap (it is at least that).'
    )
    export_name: str | None = Field(
        default=None,
        description="The current export's version folder name; ``null`` when there is none.",
    )
    last_run: str | None = Field(default=None, description='Finish (else start) time, ISO 8601.')
    version_tag: str | None = None
    dataset_sha: str | None = None
    seed: int | None = None
    group_key: str | None = Field(
        default=None, description='Row attribute the split grouped on (``image_id``).'
    )
    image_count: int | None = Field(default=None, description='Exported images.')
    object_count: int | None = Field(
        default=None, description='Exported objects (label lines) across all images.'
    )
    class_count: int | None = None
    classes_with_objects: int | None = Field(
        default=None, description='Of class_count registry classes, how many have >=1 object.'
    )
    split_counts: ExportSplitCounts | None = Field(default=None, description='Images per split.')
    split_object_counts: ExportSplitCounts | None = Field(
        default=None, description='Objects (label lines) per split.'
    )
    class_split_counts: list[ExportClassSplitCounts] | None = Field(
        default=None, description='Objects per class per split.'
    )
    require_fully_labeled_images: bool | None = Field(
        default=None, description='Whether images with an unlabeled object were left out.'
    )
    unlabeled_items_on_exported_images: int | None = Field(
        default=None,
        description=(
            'Objects on exported images the export did not label (unreviewed, or on a class '
            'it leaves out); learned as background. Excluded / dismissed items never count.'
        ),
    )
    images_with_unlabeled_items: int | None = Field(
        default=None, description='Exported images holding at least one unlabeled object.'
    )
    images_dropped_not_fully_labeled: int | None = Field(
        default=None,
        description='Images left out by require_fully_labeled_images (0 when it was off).',
    )
    skipped_items: ExportSkippedItems | None = Field(
        default=None,
        description=(
            'Validated items left out of the export, by reason. Null for an export written '
            'before this field existed, not a fabricated zero.'
        ),
    )


def _status_from_manifest(target: Path, meta: dict[str, Any]) -> ExportStatusResponse:
    split_counts = meta.get('split_counts')
    split_objects = meta.get('split_object_counts')
    class_rows = meta.get('class_split_counts')
    skipped_items = meta.get('skipped_items')
    return ExportStatusResponse(
        status='success',
        export_name=target.name,
        last_run=meta.get('finished_at') or meta.get('started_at'),
        version_tag=meta.get('version_tag'),
        dataset_sha=meta.get('dataset_sha'),
        seed=meta.get('seed'),
        group_key=meta.get('group_key'),
        image_count=meta.get('image_count'),
        object_count=meta.get('object_count'),
        class_count=meta.get('class_count'),
        classes_with_objects=meta.get('classes_with_objects'),
        split_counts=ExportSplitCounts(**split_counts) if isinstance(split_counts, dict) else None,
        split_object_counts=(
            ExportSplitCounts(**split_objects) if isinstance(split_objects, dict) else None
        ),
        require_fully_labeled_images=meta.get('require_fully_labeled_images'),
        unlabeled_items_on_exported_images=meta.get('unlabeled_items_on_exported_images'),
        images_with_unlabeled_items=meta.get('images_with_unlabeled_items'),
        images_dropped_not_fully_labeled=meta.get('images_dropped_not_fully_labeled'),
        skipped_items=(
            ExportSkippedItems(**skipped_items) if isinstance(skipped_items, dict) else None
        ),
        class_split_counts=(
            [ExportClassSplitCounts(**row) for row in class_rows]
            if isinstance(class_rows, list)
            else None
        ),
    )


@router.get('/export/status', response_model=ExportStatusResponse)
async def export_status(session: DbSessionDep) -> ExportStatusResponse:
    """Last completed export — the ``current`` symlink's manifest, if any —
    plus whether a new export is possible (``can_export`` /
    ``blocking_reasons``, from the same selection the export reads)."""
    now = await export_readiness_now(session, current_project_id())
    readiness = {
        'can_export': not now.reasons,
        'blocking_reasons': now.reasons,
        'n_objects': now.objects.n,
        'n_objects_capped': now.objects.capped,
    }
    status = await asyncio.to_thread(_last_export_status)
    return status.model_copy(update=readiness)


def _last_export_status() -> ExportStatusResponse:
    """Blocking: the pointer and the manifest are files or store requests."""
    try:
        target = _resolve_current_export_dir()
    except FileNotFoundError:
        return ExportStatusResponse(status='idle')
    meta = read_manifest(target)
    if meta is None:
        return ExportStatusResponse(status='unknown', export_name=target.name)
    try:
        return _status_from_manifest(target, meta)
    except (TypeError, ValueError) as exc:
        logger.warning('export_manifest_malformed', dir=str(target), error=str(exc))
        return ExportStatusResponse(status='unknown', export_name=target.name)


@router.get('/export/registry/{artifact}')
async def export_registry_artifact(artifact: str) -> Response:
    """Serve one frozen artifact from the *current* export snapshot.

    Serves ``class_registry.json``, ``data.yaml``, ``manifest.json``, and
    ``label_stats.json`` byte-for-byte (the front sends the stored file this route names),
    read-only, next to the export they were produced with — never the live, possibly-since-changed
    class registry. This matters because these files must be read as one
    mutually consistent set: pairing a live-registry read with a frozen
    ``data.yaml`` could describe a mismatched dataset (different class ids,
    different dense export-id remap) than the one actually exported. Callers
    that need the current, possibly-newer registry should use the live
    registry endpoints instead of this one.

    ``artifact`` is deliberately a plain ``str`` (not a ``Literal``) so an
    unknown value gets a clean 404 here rather than FastAPI's 422. The
    whitelist check happens before any key is built, and the key is built
    only from the current export's folder name and that whitelisted name.
    """
    content_type = REGISTRY_ARTIFACT_CONTENT_TYPES.get(artifact)
    if content_type is None:
        raise HTTPException(status_code=404, detail=f'unknown export artifact: {artifact!r}')

    try:
        key = await asyncio.to_thread(current_artifact_key, artifact)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail='no export available — run POST /curation/export/yolo first',
        ) from exc
    except ArtifactMissingError as exc:
        logger.warning(
            'export_registry_artifact_missing', artifact=artifact, export_name=exc.export_name
        )
        raise HTTPException(
            status_code=404,
            detail=f'export exists but is missing artifact: {artifact}',
        ) from exc

    return store_response(
        StoredFile(
            key,
            content_type,
            {'Cache-Control': 'no-store', 'Content-Disposition': content_disposition(artifact)},
        )
    )
