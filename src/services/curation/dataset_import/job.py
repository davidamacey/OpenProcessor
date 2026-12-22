"""The ``dataset_import`` and ``dataset_import_undo`` jobs as a worker runs them.

The handler is already in the project's scope. Everything a run needs comes from the rows the
start wrote (:mod:`.rows`): the request, the resolved mapping with the pinned region profile, the
scan facts. The dataset is scanned again at the start of every attempt and must still have the
``source_sha`` it had when the import was accepted (a changed dataset fails the job).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.config.curation_accessors import get_curation_config
from src.config.frame_engine import frame_engine_url
from src.db.repos import dataset_import_rows
from src.domain.job_failure import JobFailedError
from src.services.classes.registry import get_class_registry
from src.services.curation.dataset_import import record_write, rows
from src.services.curation.dataset_import.context import ImportContext
from src.services.curation.dataset_import.holdout_record import (
    mark_freeze_undone,
    persist_import_freeze,
)
from src.services.curation.dataset_import.options import DatasetImportRequest
from src.services.curation.dataset_import.paths import dataset_path_guard, local_source
from src.services.curation.dataset_import.prepare import (
    mapping_to_dict,
    materialize_created_classes,
)
from src.services.curation.dataset_import.runner import (
    ImportOutcome,
    load_pinned,
    rescan,
    run_import_job,
)
from src.services.curation.dataset_import.undo import undo_record
from src.services.curation.next_steps import cluster_regions
from src.services.models import residency
from src.tasks.runtime.context import JobResult


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from src.clients.model_pool import AsyncModelPool
    from src.clients.pe_encoder import PEEncoder
    from src.schemas.curation.processing import StageOverride
    from src.services.curation.dataset_import.scan import ScanEntry
    from src.tasks.runtime.context import JobContext


class ImportRunError(RuntimeError):
    """The import ended without importing every image (the job fails; a resume continues)."""


class ImportRowMissingError(RuntimeError):
    """The job names an import the project does not have (fail closed, nothing is written)."""


@dataclass
class IngestRuntime:
    """What the ingest service needs that a worker builds for itself: the frame engine, the frame engine
    and the encoder."""

    pool: AsyncModelPool
    engine: AsyncModelPool
    pe_encoder: PEEncoder

    async def close(self) -> None:
        await self.pool.close()
        await self.engine.close()


async def open_ingest_runtime() -> IngestRuntime:
    from src.clients.frame_engine import open_pool
    from src.clients.pe_encoder import PEEncoder
    from src.services.serving_router import open_routed_pool

    pool = await open_routed_pool(pool_size=2, max_concurrent=16)
    engine = await open_pool(pool_size=2, max_concurrent=16)
    return IngestRuntime(
        pool,
        engine,
        PEEncoder(model_pool=pool, make_room=residency.make_room_sync(frame_engine_url())),
    )


async def _import_service(
    runtime: IngestRuntime, *, need_detector: bool, stages: StageOverride | None = None
) -> Any:
    from src.services.curation.detector_class_map import ensure_detector_classes
    from src.services.curation.ingest import CurationIngestService
    from src.services.curation.ingest_detector import refreshed_ingest_profiles
    from src.services.curation.ingest_library_settings import project_recipe
    from src.services.curation.ingest_policy_store import get_ingest_policy
    from src.services.curation.location_policy_store import get_location_policy
    from src.services.models import suppression as model_suppression

    profile, *later = (await refreshed_ingest_profiles()).detectors
    if need_detector and not profile.detector_model:
        raise ImportRunError('this import runs the detector; none is configured')
    return CurationIngestService(
        model_pool=runtime.pool,
        frame_engine=runtime.engine,
        registry=await get_class_registry().snapshot(),
        profile=profile,
        later_profiles=later,
        pe_encoder=runtime.pe_encoder,
        policy=await get_ingest_policy(),
        location_policy=get_location_policy,
        class_ensurer=ensure_detector_classes,
        recipe=await project_recipe(stages),
        suppression=await model_suppression.stored_for(
            [profile.detector_model, *(p.detector_model for p in later)]
        ),
    )


def _enqueue_for(ctx: JobContext) -> Callable[[list[str]], Awaitable[None]]:
    async def enqueue(image_ids: list[str]) -> None:
        from src.services.near_duplicates.pending import enqueue_pending

        assert ctx.project_id is not None
        async with ctx.session() as session:
            await enqueue_pending(session, ctx.project_id, 'image', image_ids, 'added')

    return enqueue


async def _load(ctx: JobContext) -> rows.ImportRecord:
    import_id = uuid.UUID(str(ctx.params['import_id']))
    async with ctx.session() as session:
        record = await rows.get(session, import_id)
    if record is None:
        raise ImportRowMissingError(f'job {ctx.job_id} has no import {import_id}')
    return record


async def run_import(ctx: JobContext, runtime: IngestRuntime) -> Any:
    record = await _load(ctx)
    request = DatasetImportRequest(**record.request)
    # An export of a bucket is downloaded into this job's own scratch folder for the whole run (the
    # images are read from it) and removed when the run ends: finished, failed or cancelled.
    async with local_source(request.source, owner=f'import-{ctx.job_id}') as local:
        entries = await rescan(
            request,
            record.scan.get('source_sha'),
            path_guard=dataset_path_guard(get_curation_config().export_root),
            local=local,
        )
        return await _import_entries(ctx, runtime, record, request, entries, local)


async def _import_entries(
    ctx: JobContext,
    runtime: IngestRuntime,
    record: rows.ImportRecord,
    request: DatasetImportRequest,
    entries: list[ScanEntry],
    local: Path | None,
) -> Any:
    cfg = get_curation_config()
    resolved, profile, parents = load_pinned(record.mapping)
    # a start that died after creating some classes but before recording them
    await materialize_created_classes(resolved, get_class_registry())
    async with ctx.session() as session:
        await dataset_import_rows.set_mapping(
            session, record.id, {**record.mapping, **mapping_to_dict(resolved)}
        )
    has_region = any(t.kind == 'region' for t in resolved.targets.values())
    service = await _import_service(
        runtime,
        need_detector=request.options.processing == 'propose'
        or (has_region and parents == 'detect'),
        stages=request.options.stages,
    )
    import_ctx = ImportContext(
        import_id=str(record.id),
        options=request.options,
        resolved=resolved,
        profile=profile,
        parents=parents,
        source_sha=str(record.scan['source_sha']),
        source_format=str(record.scan.get('source_format', '')),
        source_root=local or Path(str(record.scan.get('source_root', ''))),
        service=service,
        upload_root=Path(cfg.upload_root),
        export_root=Path(cfg.export_root) if cfg.export_root else None,
        freeze_test=bool(record.scan.get('freeze_test')),
        ledger=rows.Ledger(ctx.session, record.id),
        enqueue_pending=_enqueue_for(ctx),
    )
    outcome = await run_import_job(ctx, import_ctx, entries)
    return await finish(ctx.session, import_ctx, record, outcome, total=len(entries))


async def finish(
    sessions: rows.Sessions,
    import_ctx: ImportContext,
    record: rows.ImportRecord,
    outcome: ImportOutcome,
    *,
    total: int,
) -> Any:
    """Turn how the loop ended into the job's end: cancel, failure, or the result."""
    if outcome.cancelled:
        return {'import_id': str(record.id), 'cancelled': True}
    if outcome.error and outcome.error_code:
        raise JobFailedError(outcome.error_code, outcome.error)
    if outcome.error or outcome.failed_chunks:
        raise ImportRunError(outcome.error or f'chunks failed: {outcome.failed_chunks}')
    if import_ctx.freeze_test and not record.scan.get('freeze_record'):
        freeze = await persist_import_freeze(import_ctx, record.scan.get('test_split') or {})
        if freeze is not None:
            async with sessions() as session:
                await dataset_import_rows.merge_scan(
                    session, record.id, {'freeze_record': str(freeze)}
                )
    report = outcome.report
    await record_write.finish_operation(import_ctx, count=report.labels_written)
    next_steps = []
    if report.boxes_written or report.standalone_regions:
        next_steps.append(cluster_regions())
    return JobResult(
        {'import_id': str(record.id), 'images_total': total, 'next_steps': next_steps},
        with_errors=bool(report.images_failed or report.images_skipped),
    )


async def run_undo(ctx: JobContext) -> Any:
    record = await _load(ctx)
    ledger = rows.Ledger(ctx.session, record.id)
    report = await undo_record(
        str(record.id),
        remove_images=bool(ctx.params.get('remove_images', True)),
        job_id=ctx.job_id,
        deprecate_created_classes=bool(ctx.params.get('deprecate_created_classes', True)),
        created_classes=record.mapping.get('created_classes') or {},
    )
    await mark_freeze_undone(record.scan.get('freeze_record'))
    await ledger.mark_undone()
    return {'import_id': str(record.id), 'undo': report.to_dict()}


__all__ = [
    'ImportRowMissingError',
    'ImportRunError',
    'IngestRuntime',
    'finish',
    'open_ingest_runtime',
    'run_import',
    'run_undo',
]
