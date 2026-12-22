"""The training preflight: every check, in the published order, bundled into one report.

Each check appends a row whether it passes or not, so the UI can render the full
table (and show which checks ran). ``POST /train/preflight`` returns the report;
``/start`` runs the same function and refuses on a blocking row.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from src.config.project_context import current_project_id
from src.core.exceptions import RequestRejectedError
from src.db.repos.export_counts import pending_region_items, validated_counts_per_class
from src.db.repos.near_dup_holdout import holdout_total
from src.db.session import project_tx
from src.domain.gpu_claims import containers_to_stop, needs_service_stop, parse_cuda_visible_devices
from src.services.classes.registry import get_class_registry
from src.services.curation.export_choice import resolve_export_choice
from src.services.curation.export_fetch import readable_export
from src.services.curation.export_manifest import ExportManifestUnreadableError
from src.services.curation.export_readiness import (
    export_class_split_check,
    export_size_check,
    export_splits_check,
    export_unlabeled_objects_check,
)
from src.services.rejections import rejection
from src.services.training import jobs as train_jobs
from src.services.training.augmentation_presets import PRESET_IDS
from src.services.training.preflight_checks import (
    MIN_FREE_DISK_GB,
    SINGLE_CLASS_DATASET_KINDS,
    PreflightCheck,
    PreflightReport,
    append_label_scan_checks,
    append_single_class_data_checks,
    augmentation_preset_error,
    class_balance_check,
    classes_to_judge,
    export_class_map_check,
    free_gb,
    ingest_idle_check,
    read_export_manifest,
    resolve_disk_check_path,
    resolve_target_classes,
    test_holdout_check,
    training_volume_mount_sane,
    unresolvable_include_classes,
)
from src.services.training.profiles import RESERVED_OPTIMIZERS_YOLO26
from src.services.training.trainer_reachability import (
    arbiter_consumer_live,
    probe_trainer_reachable,
    read_trainer_gpu_order,
)


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.training.job_models import AugmentationSpec, TrainJobSpec


def refuse_unknown_augmentation_preset(augmentation: AugmentationSpec | None) -> None:
    """``422`` (even with ``force``) before any GPU claim or job write: the
    trainer can never build an unknown preset."""
    error = augmentation_preset_error(augmentation)
    if error is not None:
        raise RequestRejectedError(
            status_code=422,
            detail={
                'message': error,
                'field': 'augmentation.preset',
                'valid_presets': list(PRESET_IDS),
            },
        )


def refuse_empty_val_split(report: PreflightReport) -> None:
    """422 ``empty_val_split`` even with ``force``: the trainer cannot
    validate on an empty val folder, so this is a hard failure, not a
    warning ``force`` may bypass (balance/size warnings still can)."""
    row = next((c for c in report.checks if c.name == 'export_splits_nonempty'), None)
    if row is None or row.severity != 'block':
        return
    if 'val' in ((row.detail or {}).get('empty_splits') or []):
        raise rejection(422, 'empty_val_split', row.message)


def refuse_export_class_map_missing(report: PreflightReport) -> None:
    """422 ``export_class_map_missing`` even with ``force``: an export whose classes do not
    resolve to project classes by name gives a model nobody can promote, so the run is refused
    before it claims a GPU instead of failing in the trainer."""
    row = next((c for c in report.checks if c.name == 'export_class_map'), None)
    if row is not None and row.severity == 'block':
        raise rejection(422, 'export_class_map_missing', row.message)


def _dataset_export_check(spec: TrainJobSpec) -> PreflightCheck | None:
    """A blocking row when the run names no export and none is current (``None`` otherwise).

    The ref was resolved before preflight (``jobs.run_spec``): a ref outside the project is
    refused there, so no check ever reads a foreign export.
    """
    if spec.dataset_export_dir:
        return None
    return PreflightCheck(
        name='dataset_export',
        severity='block',
        message=(
            'no export was named and no export exists yet. Run POST /export/yolo first, '
            'or name an export in dataset_export.'
        ),
    )


def _optimizer_check(spec: TrainJobSpec) -> PreflightCheck:
    optimizer = (spec.hyperparameters or {}).get('optimizer')
    if isinstance(optimizer, str) and optimizer.lower() in {
        o.lower() for o in RESERVED_OPTIMIZERS_YOLO26
    }:
        return PreflightCheck(
            name='optimizer_not_auto',
            severity='block',
            message=(
                "optimizer='auto' is reserved on YOLO26 (Ultralytics issue "
                '#23696). Use MuSGD explicitly.'
            ),
            detail={'optimizer': optimizer},
        )
    return PreflightCheck(
        name='optimizer_not_auto',
        severity='ok',
        message=f'optimizer={optimizer or "MuSGD (default)"} is allowed',
    )


def _augmentation_check(spec: TrainJobSpec) -> PreflightCheck:
    """The augmentation preset is one the trainer can build."""
    preset_error = augmentation_preset_error(spec.augmentation)
    if preset_error is not None:
        return PreflightCheck(
            name='augmentation_preset',
            severity='block',
            message=preset_error,
            detail={
                'preset': spec.augmentation.preset if spec.augmentation else None,
                'valid_presets': list(PRESET_IDS),
            },
        )
    enabled = spec.augmentation is not None and spec.augmentation.enabled
    return PreflightCheck(
        name='augmentation_preset',
        severity='ok',
        message=(
            f'augmentation preset {spec.augmentation.preset!r} is available'
            if enabled and spec.augmentation is not None
            else 'augmentation disabled; no preset to check'
        ),
    )


def _free_disk_check(spec: TrainJobSpec) -> PreflightCheck:
    disk_check_path = resolve_disk_check_path(spec)
    if not training_volume_mount_sane(disk_check_path):
        return PreflightCheck(
            name='free_disk',
            severity='block',
            message=(
                f'{disk_check_path} appears to be on the same filesystem as '
                "the container's own root — cannot see the trainer data "
                'volume. Check the bind mount before training.'
            ),
            detail={'path': disk_check_path},
        )
    free = free_gb(disk_check_path)
    if free is None:
        return PreflightCheck(
            name='free_disk',
            severity='unknown',
            message=f'could not stat {disk_check_path} for free disk space',
            detail={'path': disk_check_path},
        )
    if free < MIN_FREE_DISK_GB:
        return PreflightCheck(
            name='free_disk',
            severity='block',
            message=(
                f'Only {free:.1f} GB free on {disk_check_path} — need '
                f'≥{MIN_FREE_DISK_GB} GB. Free space before training.'
            ),
            detail={'free_gb': round(free, 1), 'required_gb': MIN_FREE_DISK_GB},
        )
    return PreflightCheck(
        name='free_disk', severity='ok', message=f'{free:.1f} GB free on {disk_check_path}'
    )


async def _trainer_reachable_check() -> PreflightCheck:
    """Without this, /start queues the run and it sits in ``queued`` until the queue-wait limit
    if no trainer was ever started."""
    severity, detail = await probe_trainer_reachable()
    return PreflightCheck(name='trainer_reachable', severity=severity, message=detail)


async def _gpu_arbiter_check(spec: TrainJobSpec) -> PreflightCheck | None:
    """The GPU arbiter worker is there to stop what this claim requires.

    ``containers_to_stop()`` names the GPU-resident services (e.g. a large vLLM/frame engine process)
    this run's GPU claim must free. The trainer waits for the ``gpu_arbiter`` tick, which runs
    only in ``gpu-arbiter-worker``; with no such worker the run would start and fail with
    ``gpu_busy`` after the wait. Blocking here (not just at /start) means the form surfaces the
    failure before the user submits.
    """
    required_stop_names = containers_to_stop(spec.cuda_visible_devices)
    if not required_stop_names:
        return None
    if not await arbiter_consumer_live():
        return PreflightCheck(
            name='gpu_arbiter',
            severity='block',
            message=(
                'no GPU arbiter worker is running (queue arbiter; start the gpu-arbiter overlay) '
                f'-- cannot stop {", ".join(required_stop_names)} for this GPU claim'
            ),
        )
    return PreflightCheck(
        name='gpu_arbiter',
        severity='ok',
        message=f'will stop: {", ".join(required_stop_names)}',
    )


async def _trainer_gpus_check(spec: TrainJobSpec) -> PreflightCheck:
    """The trainer is actually attached to the requested host GPU(s).

    ``OP_GPU_ALLOWED_IDS`` only says a host id is *policy-permitted*; it says
    nothing about which container is physically pinned to it. Without this, a
    request for a GPU the trainer container was never attached to (device_ids /
    ``OP_TRAIN_GPU_ORDER`` drift, or a GPU-policy change that forgot to redeploy
    the trainer) is queued and sits in ``queued``/``starting`` forever with
    no error. The trainer worker records the cards it sees in ``worker_capabilities``
    at start; no row for the live consumer only downgrades this to a warning.
    """
    trainer_gpu_order = await read_trainer_gpu_order()
    requested_ids = parse_cuda_visible_devices(spec.cuda_visible_devices)
    if trainer_gpu_order is None:
        return PreflightCheck(
            name='trainer_gpus',
            severity='warn',
            message=(
                'no trainer capabilities recorded -- cannot verify the trainer '
                'is attached to the requested GPU(s)'
            ),
        )
    if unattached := [i for i in requested_ids if i not in trainer_gpu_order]:
        return PreflightCheck(
            name='trainer_gpus',
            severity='block',
            message=f'trainer is attached to host GPUs {trainer_gpu_order}; requested {unattached}',
            detail={'trainer_gpu_order': trainer_gpu_order, 'requested': requested_ids},
        )
    return PreflightCheck(
        name='trainer_gpus',
        severity='ok',
        message=f'trainer is attached to host GPUs {trainer_gpu_order}',
    )


async def _active_run_check() -> PreflightCheck:
    active = await train_jobs.get_active_job()
    if active is not None and active.state in ('queued', 'starting', 'running', 'exporting'):
        return PreflightCheck(
            name='active_run',
            severity='block',
            message=(
                f'Another run is in progress (job_id={active.job_id}, '
                f'state={active.state}). Cancel or wait for it to finish.'
            ),
            detail={'job_id': active.job_id, 'state': active.state},
        )
    return PreflightCheck(
        name='active_run', severity='ok', message='No other training run in progress'
    )


def _include_classes_check(spec: TrainJobSpec, include_classes: list[int]) -> PreflightCheck:
    """``include_classes`` all resolve against this export. An unresolvable id
    (deprecated, typo, or a class this export never had) used to surface as a 500
    or a job that failed minutes into a run; it is caught here, at the API
    boundary. Not run for single-class jobs, which have no ``include_classes``."""
    unresolvable = unresolvable_include_classes(spec.dataset_export_dir, include_classes)
    if unresolvable:
        return PreflightCheck(
            name='include_classes_resolvable',
            severity='block',
            message=(
                f'include_classes has {len(unresolvable)} id(s) not in this '
                f"export's active class set (deprecated, typo, or never "
                f'exported): {unresolvable}'
            ),
            detail={'unresolvable_class_ids': unresolvable},
        )
    return PreflightCheck(
        name='include_classes_resolvable',
        severity='ok',
        message=f'All {len(include_classes)} include_classes ids resolve in this export',
    )


async def _multi_class_data_checks(
    session: AsyncSession, target_classes: list[int], *, chosen: bool
) -> tuple[list[PreflightCheck], list[int]]:
    """Per-class validated counts and test-holdout coverage of the export cohort, judged over the
    classes the run trains on (:func:`classes_to_judge`); those classes come back with the rows so
    the export's class-coverage row judges the same ones."""
    if not target_classes:
        # Test-holdout is still emitted so the UI can render the row.
        return [
            PreflightCheck(
                name='class_balance',
                severity='block',
                message='No classes selected and registry is empty',
            ),
            PreflightCheck(
                name='test_holdout',
                severity='block',
                message='Cannot evaluate test holdout — no target classes resolved',
            ),
        ], []
    project_id = current_project_id()
    async with project_tx(session, project_id):
        choice = await resolve_export_choice(session, project_id, None)
        counts, test_counts = await validated_counts_per_class(
            session, project_id, target_classes, excluded_detector_ids=choice.analyser_ids
        )
        frozen = await holdout_total(session, project_id) > 0
    registry = await get_class_registry().snapshot()
    judged = classes_to_judge(target_classes, counts, chosen=chosen)
    return [
        class_balance_check(judged, counts, registry),
        test_holdout_check(judged, test_counts, registry, frozen=frozen),
    ], judged


def _export_readiness_inputs(
    manifest: dict[str, Any], judged: list[int], *, is_single_class: bool
) -> list[tuple[str, tuple[str, str, dict[str, Any]]]]:
    """Export readiness: not empty, trainable splits, class coverage, unlabeled objects.

    Per-class coverage and the unlabeled-object counts are multi-class only: a
    single-class export has one target class, which the overall train/val check
    already covers, and only the multi-class exporter records the unlabeled counts.
    """
    class_split_result = (
        (
            'ok',
            (
                'not applicable for this dataset kind (single-class: covered by '
                'export_splits_nonempty)'
            ),
            {},
        )
        if is_single_class
        else export_class_split_check(manifest, judged)
    )
    unlabeled_result = (
        ('ok', 'not applicable for this dataset kind (single-class)', {})
        if is_single_class
        else export_unlabeled_objects_check(manifest)
    )
    return [
        ('export_not_empty', export_size_check(manifest)),
        ('export_splits_nonempty', export_splits_check(manifest)),
        ('export_class_split_coverage', class_split_result),
        ('export_unlabeled_objects', unlabeled_result),
    ]


def _export_readiness_checks(
    manifest: dict[str, Any], judged: list[int], *, is_single_class: bool
) -> list[PreflightCheck]:
    results = _export_readiness_inputs(manifest, judged, is_single_class=is_single_class)
    return [
        PreflightCheck(name=name, severity=severity, message=message, detail=detail or None)
        for name, (severity, message, detail) in results
    ]


def _unregistered_class_ids_check(manifest: dict[str, Any]) -> PreflightCheck | None:
    """Validated items the export dropped for an unregistered class id."""
    dropped = manifest.get('dropped_unregistered_class_ids')
    if not isinstance(dropped, dict):
        return None
    total = sum(int(v) for v in dropped.values())
    return PreflightCheck(
        name='unregistered_class_ids',
        severity='warn' if total else 'ok',
        message=(
            f'{total:,} item(s) were left out of this export because their '
            f'class id is not in the registry ({", ".join(sorted(dropped))}). '
            'Relabel or undo them in curation, then re-export.'
            if total
            else 'every exported item has a registered class id'
        ),
        detail={'dropped_unregistered_class_ids': dropped},
    )


def _read_manifest(spec: TrainJobSpec, checks: list[PreflightCheck]) -> dict[str, Any]:
    """The export manifest ({} when unreadable, with a blocking row). A single-class
    export validates from its own manifest (disk dataset), not the multi-class
    registry's ``class_validated`` counts."""
    try:
        return read_export_manifest(spec.dataset_export_dir)
    except ExportManifestUnreadableError as exc:
        checks.append(PreflightCheck(name='export_manifest', severity='block', message=str(exc)))
        return {}


async def _data_checks(
    spec: TrainJobSpec,
    session: AsyncSession,
    manifest: dict[str, Any],
    checks: list[PreflightCheck],
    *,
    is_single_class: bool,
) -> list[int]:
    """Data sufficiency (single-class-aware), then the label scan. Returns the classes the run is
    judged on (none for a single-class export)."""
    judged: list[int] = []
    target_classes = [] if is_single_class else await resolve_target_classes(spec)
    if not is_single_class and spec.include_classes:
        checks.append(_include_classes_check(spec, spec.include_classes))
    if is_single_class:
        append_single_class_data_checks(checks, manifest)
    else:
        rows, judged = await _multi_class_data_checks(
            session, target_classes, chosen=bool(spec.include_classes)
        )
        checks.extend(rows)
    append_label_scan_checks(checks, spec, manifest, is_single_class)
    return judged


async def run_preflight(spec: TrainJobSpec, session: AsyncSession) -> PreflightReport:
    """Run every preflight check and return the bundled report.

    With a bucket store the checks that read the export (manifest, class registry, label scan)
    run on a labels-only copy in a scratch folder that is removed when the report is built, also
    when a check raises. The run itself keeps the logical ``dataset_export_dir``.
    """
    async with readable_export(
        spec.dataset_export_dir, owner=f'preflight-{uuid.uuid4().hex}', labels_only=True
    ) as folder:
        local = (
            spec
            if folder == spec.dataset_export_dir
            else spec.model_copy(update={'dataset_export_dir': folder})
        )
        return await _run_checks(local, session)


async def _run_checks(spec: TrainJobSpec, session: AsyncSession) -> PreflightReport:
    checks: list[PreflightCheck] = []
    if (missing := _dataset_export_check(spec)) is not None:
        checks.append(missing)

    checks.append(_optimizer_check(spec))
    checks.append(_augmentation_check(spec))
    checks.append(_free_disk_check(spec))
    checks.append(await _trainer_reachable_check())
    if (arbiter := await _gpu_arbiter_check(spec)) is not None:
        checks.append(arbiter)
    checks.append(await _trainer_gpus_check(spec))
    checks.append(await _active_run_check())

    manifest = _read_manifest(spec, checks)
    # A subset run resolves its classes through the same map (``include_classes_resolvable``).
    if (
        not spec.include_classes
        and (class_map := export_class_map_check(spec.dataset_export_dir)) is not None
    ):
        checks.append(class_map)
    is_single_class = manifest.get('dataset_kind') in SINGLE_CLASS_DATASET_KINDS
    judged = await _data_checks(spec, session, manifest, checks, is_single_class=is_single_class)
    checks.extend(_export_readiness_checks(manifest, judged, is_single_class=is_single_class))
    if (unregistered := _unregistered_class_ids_check(manifest)) is not None:
        checks.append(unregistered)
    # Claiming the GPUs stops GPU-scoped ingest containers: warn when ingest is active.
    if needs_service_stop(spec.cuda_visible_devices):
        stopped = containers_to_stop(spec.cuda_visible_devices)
        project_id = current_project_id()
        async with project_tx(session, project_id):
            pending = await pending_region_items(session, project_id)
        checks.append(ingest_idle_check(pending, stopped))

    blocked = any(c.severity == 'block' for c in checks)
    summary = (
        'BLOCKED — fix the highlighted checks before training'
        if blocked
        else 'All checks passed (warnings allowed)'
    )
    return PreflightReport(blocked=blocked, checks=checks, summary=summary)
