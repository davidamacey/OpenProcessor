"""Preflight models and check helpers for training jobs (no FastAPI dependency)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field, computed_field

from src.config import get_curation_config
from src.config.env import env_str
from src.domain.display_names import class_display_name
from src.services.classes.registry import get_class_registry
from src.services.curation.dataset_thresholds import (
    HARD_MIN_CROPS_PER_CLASS,
    MIN_TEST_CROPS_PER_CLASS,
    WARN_MIN_CROPS_PER_CLASS,
    dataset_thresholds,
)
from src.services.curation.export_manifest import read_manifest_file
from src.services.training.augmentation_presets import unknown_preset_error


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.services.training.job_models import AugmentationSpec, TrainJobSpec


config = get_curation_config()


PreflightSeverity = Literal['ok', 'warn', 'block', 'unknown']


CHECK_LABELS: dict[str, str] = {
    'active_run': 'Another run',
    'augmentation_preset': 'Augmentation preset',
    'class_balance': 'Class balance',
    'dataset_export': 'Dataset export',
    'empty_labels': 'Empty labels',
    'export_class_map': 'Classes by name',
    'export_class_split_coverage': 'Class coverage in the splits',
    'export_manifest': 'Export manifest',
    'export_not_empty': 'Export has images',
    'export_splits_nonempty': 'Train, validation and test splits',
    'export_unlabeled_objects': 'Unlabeled objects',
    'free_disk': 'Free disk space',
    'gpu_arbiter': 'GPU hand-over',
    'include_classes_resolvable': 'Chosen classes',
    'ingest_idle': 'Ingest backlog',
    'optimizer_not_auto': 'Optimizer',
    'region_pairing': 'Region pairing',
    'test_holdout': 'Test set',
    'trainer_gpus': 'Trainer GPUs',
    'trainer_reachable': 'Trainer service',
    'unregistered_class_ids': 'Classes in the export',
}
"""The served name of each preflight row, keyed by the row's ``name``. Every row the code can
emit is here (``tests/curation/test_preflight_check_labels.py`` reads the sources for them)."""


class PreflightCheck(BaseModel):
    """Single row in the preflight report."""

    name: str
    severity: PreflightSeverity
    message: str
    detail: dict[str, Any] | None = None

    # A plain method: computed_field wraps it in the property itself, and mypy rejects any decorator above an
    # explicit @property (mypy issue 14461). Read it through model_dump.
    @computed_field
    def label(self) -> str:
        """What the form shows for ``name``; a ``KeyError`` for a row nobody named."""
        return CHECK_LABELS[self.name]


class PreflightReport(BaseModel):
    """Bundled preflight result the frontend renders inline on the form."""

    blocked: bool
    checks: list[PreflightCheck]
    summary: str = ''
    # The per-class cut points the class_balance / test_holdout checks use.
    thresholds: dict[str, int] = Field(default_factory=dataset_thresholds)


# Disk-space threshold (≥50 GB free on the training-data volume).
MIN_FREE_DISK_GB = 50


def ingest_idle_check(pending: int, stopped: Sequence[str]) -> PreflightCheck:
    """The ``ingest_idle`` check for a claim that stops ``stopped`` containers.
    ``pending`` is exact (the region summary); a database failure raises before this runs."""
    stopped_names = ', '.join(stopped)
    if pending > 0:
        return PreflightCheck(
            name='ingest_idle',
            severity='warn',
            message=(
                f'{pending:,} objects are still pending region '
                f'detection/verification. This run stops {stopped_names}, '
                'pausing that ingest until the run finishes (it auto-resumes '
                'afterward).'
            ),
            detail={'pending_ingest': pending, 'stops_containers': list(stopped)},
        )
    return PreflightCheck(
        name='ingest_idle',
        severity='ok',
        message=f'No ingest backlog — safe to stop {stopped_names} for training',
        detail={'stops_containers': list(stopped)},
    )


async def resolve_target_classes(spec: TrainJobSpec) -> list[int]:
    """Resolve the effective class list for a spec.

    ``include_classes=None`` → every non-deprecated item class in the registry
    (the active profile's region class labels sub-boxes, never a whole item, so
    it has no per-item samples to require).
    """
    if spec.include_classes:
        return list(spec.include_classes)
    from src.services.curation.region_class import item_classes

    registry = await get_class_registry().snapshot()
    return [c.class_id for c in item_classes(registry.classes)]


def augmentation_preset_error(augmentation: AugmentationSpec | None) -> str | None:
    """Error for an enabled augmentation block naming an unknown preset.

    A disabled block's preset is never built by the trainer, so it isn't
    judged. Checked by preflight and, ahead of every side effect, by
    ``/start`` and ``/start_campaign``.
    """
    if augmentation is None or not augmentation.enabled:
        return None
    return unknown_preset_error(augmentation.preset)


def _class_name(registry: Any, class_id: int) -> str:
    """The name a message says for a class: its display name, never the id it is stored by."""
    entry = registry.get(class_id)
    return class_display_name(entry.class_name) if entry else f'class_{class_id}'


def classes_to_judge(
    target_classes: Sequence[int], counts: dict[int, int], *, chosen: bool
) -> list[int]:
    """The classes a run trains on, which the balance and test-set checks judge: the ones the
    person chose, else those with a checked object. Export and the trainer leave a class nobody
    labeled out, so a registry seeded with classes the project does not use never fails a check.
    ``counts`` is the checked objects per class id (:func:`validated_counts_per_class`)."""
    if chosen:
        return list(target_classes)
    return [c for c in target_classes if counts.get(c, 0) > 0]


def class_balance_check(
    target_classes: list[int], counts: dict[int, int], registry: Any
) -> PreflightCheck:
    """The ``class_balance`` row: validated crops per class against the hard and recommended
    floors. ``registry`` is anything with ``get(class_id)`` returning an entry with ``class_name``;
    the dataset readiness checklist runs this same function. ``target_classes`` are the judged
    ones (:func:`classes_to_judge`); with none, no class has a checked object."""
    if not target_classes:
        return PreflightCheck(
            name='class_balance',
            severity='block',
            message='No class has a checked object yet, so there is nothing to train on.',
        )
    below_hard: list[dict[str, Any]] = []
    below_recommended: list[dict[str, Any]] = []
    for cid in target_classes:
        n = counts.get(cid, 0)
        row = {'class_id': cid, 'name': _class_name(registry, cid), 'validated': n}
        if n < HARD_MIN_CROPS_PER_CLASS:
            below_hard.append(row)
        elif n < WARN_MIN_CROPS_PER_CLASS:
            below_recommended.append(row)
    if below_hard:
        return PreflightCheck(
            name='class_balance',
            severity='block',
            message=(
                f'{_classes_phrase(len(below_hard))} fewer than {HARD_MIN_CROPS_PER_CLASS} '
                f'checked objects, the least training can run on: '
                f'{_weakest(below_hard, "validated")}'
            ),
            detail={'classes': below_hard},
        )
    if below_recommended:
        return PreflightCheck(
            name='class_balance',
            severity='warn',
            message=(
                f'{_classes_phrase(len(below_recommended))} fewer than '
                f'{WARN_MIN_CROPS_PER_CLASS} checked objects, the recommended amount: '
                f'{_weakest(below_recommended, "validated")}'
            ),
            detail={'classes': below_recommended},
        )
    return PreflightCheck(
        name='class_balance',
        severity='ok',
        message=(
            f'All {len(target_classes)} classes have at least {WARN_MIN_CROPS_PER_CLASS} checked objects'
        ),
    )


_LISTED_CLASSES = 5


def _classes_phrase(n: int) -> str:
    return f'{n:,} class has' if n == 1 else f'{n:,} classes have'


def _weakest(rows: list[dict[str, Any]], count_key: str) -> str:
    """The few classes with the least crops, as ``name (n)``, then how many more there are."""
    shown = sorted(rows, key=lambda r: (r[count_key], r['name']))[:_LISTED_CLASSES]
    text = ', '.join(f'{r["name"]} ({r[count_key]})' for r in shown)
    more = len(rows) - len(shown)
    return f'{text} and {more:,} more' if more else text


def test_holdout_check(
    target_classes: list[int], test_counts: dict[int, int], registry: Any, *, frozen: bool
) -> PreflightCheck:
    """The ``test_holdout`` row: test-holdout crops per class against the per-class floor.
    ``target_classes`` are the judged ones (:func:`classes_to_judge`); ``frozen`` is whether any
    object is held out now, so the advice is to freeze a test set or to freeze it again."""
    if not target_classes:
        return PreflightCheck(
            name='test_holdout',
            severity='unknown',
            message='The test set cannot be judged until a class has a checked object.',
        )
    thin: list[dict[str, Any]] = []
    for cid in target_classes:
        n = test_counts.get(cid, 0)
        if n < MIN_TEST_CROPS_PER_CLASS:
            thin.append({'class_id': cid, 'name': _class_name(registry, cid), 'test_crops': n})
    if thin:
        return PreflightCheck(
            name='test_holdout',
            severity='block' if any(r['test_crops'] == 0 for r in thin) else 'warn',
            message=(
                f'{_classes_phrase(len(thin))} fewer than {MIN_TEST_CROPS_PER_CLASS} '
                f'objects kept back for testing: {_weakest(thin, "test_crops")}. '
                f'{"Freeze the test set again." if frozen else "Freeze a test set."}'
            ),
            detail={'classes': thin},
        )
    return PreflightCheck(
        name='test_holdout',
        severity='ok',
        message=f'All classes have at least {MIN_TEST_CROPS_PER_CLASS} objects kept back for testing',
    )


def free_gb(path: str) -> float | None:
    """Free disk space on ``path``'s filesystem, in GB.

    This used to fail OPEN on any ``OSError`` (return ``float('inf')``,
    i.e. "infinite free space") — the exact opposite of a safe default.
    ``None`` now means "couldn't determine", which the caller reports as
    ``severity='unknown'``, never ``'ok'``.
    """
    try:
        usage = shutil.disk_usage(_nearest_existing(path))
    except OSError:
        return None
    return usage.free / (1024**3)


def _nearest_existing(path: str) -> Path:
    """``path`` or its closest existing ancestor -- a staging dir on a fresh
    volume doesn't exist until the first run, but its mount does. Raises
    ``OSError`` for anything other than a missing component."""
    for candidate in (Path(path), *Path(path).parents):
        try:
            candidate.stat()
        except FileNotFoundError:
            continue
        return candidate
    return Path('/')


def resolve_disk_check_path(spec: TrainJobSpec) -> str:
    """Pick the path to stat for the free-disk check.

    Previously hardcoded to a host data-volume root — inside the api
    container, only specific subpaths under that root (e.g. a
    deployment-specific training-data mount, see the deployment's own
    compose overlay) are bind-mounted from the real training-data volume;
    the root itself resolves to the container's own overlay filesystem, which
    almost always has plenty of headroom regardless of whether the real
    training volume is anywhere near full. Prefer the export dir itself
    (guaranteed to be on the real volume once a job names one) and fall
    back to ``OP_TRAIN_STAGING`` (the same env var the trainer/API compose
    services already use for the training-data root).
    """
    if spec.dataset_export_dir and Path(spec.dataset_export_dir).exists():
        return str(spec.dataset_export_dir)
    # P1-deferred: nested under the bound project's own state dir (rather
    # than the global state_dir) so a fallback disk-space check never
    # points at another project's volume.
    return env_str('OP_TRAIN_STAGING', str(config.project_state_dir / 'training_staging'))


def training_volume_mount_sane(path: str) -> bool:
    """False if ``path`` is on the same device as ``/``.

    A strong signal the real training-data volume isn't actually mounted
    into this container at ``path`` — e.g. a dev box or misconfigured
    compose file where the bind mount silently didn't take, leaving
    ``path`` resolving to the container's own root filesystem. A path that
    doesn't exist yet (fresh volume, staging dir not created) is judged by
    its nearest existing ancestor. Any other ``OSError`` is treated as
    "can't confirm it's sane" (False), not a soft pass.
    """
    try:
        existing = _nearest_existing(path)
        if existing == Path('/'):
            return False
        return existing.stat().st_dev != Path('/').stat().st_dev
    except OSError:
        return False


def read_export_manifest(dataset_export_dir: str | None) -> dict[str, Any]:
    """The ``manifest.json`` of the export in a local folder (a bucket export's labels copy): ``{}``
    when there is no export or no manifest file;
    :class:`~src.services.curation.export_manifest.ExportManifestUnreadableError` when the file is
    there but unreadable."""
    if not dataset_export_dir:
        return {}
    return read_manifest_file(Path(dataset_export_dir)) or {}


def unresolvable_include_classes(
    dataset_export_dir: str | None, include_classes: list[int]
) -> list[int]:
    """Return the subset of ``include_classes`` this export can't resolve.

    Mirrors ``docker/trainer/subset_dataset.py::_read_export_id_map``'s own
    "unknown" guard, just run at API preflight time instead of minutes into
    a trainer-container run. If the export's ``class_registry.json`` or its
    ``export_id_map`` is missing/unreadable, every requested id is reported
    unresolvable — that's a real blocker (an export without a Phase 5
    dense-id map can't be subset-trained at all), not a soft skip.
    """
    if not dataset_export_dir:
        return list(include_classes)
    from pathlib import Path

    try:
        payload = json.loads((Path(dataset_export_dir) / 'class_registry.json').read_text())
    except (OSError, ValueError):
        return list(include_classes)
    export_id_map = payload.get('export_id_map')
    if not isinstance(export_id_map, dict):
        return list(include_classes)
    return [c for c in include_classes if str(c) not in export_id_map]


def _class_map_gap(payload: Any) -> str | None:
    """Why ``class_registry.json``'s ``export_id_map`` cannot name every dense class (``None`` when
    it maps registry ids onto exactly ``0..N-1``, N the export's class count)."""
    if not isinstance(payload, dict):
        return 'class_registry.json is not a JSON object'
    raw = payload.get('export_id_map')
    try:
        dense = sorted(int(v) for v in raw.values()) if isinstance(raw, dict) else []
    except (TypeError, ValueError):
        return 'class_registry.json has a malformed export_id_map'
    names = payload.get('names')
    expected = len(names) if isinstance(names, list) else len(dense)
    if dense and dense == list(range(expected)):
        return None
    if payload.get('box_source') == 'region' and isinstance(names, list) and names:
        return (
            f'no class of the project is named {names[0]!r}, the class of this region export: '
            f'add a class named {names[0]!r} and export again'
        )
    return 'class_registry.json maps no registry class to the export classes: export again'


def export_class_map_check(dataset_export_dir: str | None) -> PreflightCheck | None:
    """A whole-export run's classes resolve by name through the export's ``export_id_map``.

    The trainer turns that map into ``class_remap.json`` and promote names the model's classes
    from it; an export without one would train for nothing and fail deep in the trainer, so the
    run is refused here (``None`` when there is no export to read: another row blocks that)."""
    if not dataset_export_dir:
        return None
    path = Path(dataset_export_dir) / 'class_registry.json'
    try:
        gap = _class_map_gap(json.loads(path.read_text(encoding='utf-8')))
    except (OSError, ValueError) as exc:
        gap = f'class_registry.json is unreadable: {exc}'
    if gap is not None:
        return PreflightCheck(
            name='export_class_map',
            severity='block',
            message=f'this export cannot be trained: {gap}',
        )
    return PreflightCheck(
        name='export_class_map',
        severity='ok',
        message='every export class resolves to a project class by name',
    )


# Export manifests whose data sufficiency must be judged from the manifest
# itself rather than the multi-class registry. ``single_class`` is what
# :mod:`src.services.curation.export_single_class` writes. The retired
# ``lpr_single_class`` alias is not accepted: a manifest carrying it
# must be re-exported, not silently treated as single-class.
SINGLE_CLASS_DATASET_KINDS: frozenset[str] = frozenset({'single_class'})


def _single_class_label(manifest: dict[str, Any]) -> str:
    """Human-readable name of a single-class export's target class."""
    name = manifest.get('class_name')
    if name:
        return str(name)
    names = manifest.get('class_names')
    if isinstance(names, list) and names:
        return ', '.join(str(n) for n in names)
    return 'target class'


def append_single_class_data_checks(checks: list[PreflightCheck], manifest: dict[str, Any]) -> None:
    """Single-class data-sufficiency checks read from the export manifest.

    A narrowed export's labels live on disk, and the multi-class
    ``class_validated`` counts for its target class are typically ~0 — which
    would wrongly block. Validate from the manifest's positive + test-split
    counts instead.
    """
    label = _single_class_label(manifest)
    pos = int(manifest.get('positive_images') or 0)
    if pos < HARD_MIN_CROPS_PER_CLASS:
        checks.append(
            PreflightCheck(
                name='class_balance',
                severity='block',
                message=(
                    f'{label} has {pos} labeled positive frames '
                    f'(< hard floor {HARD_MIN_CROPS_PER_CLASS})'
                ),
                detail={'positive_images': pos},
            )
        )
    elif pos < WARN_MIN_CROPS_PER_CLASS:
        checks.append(
            PreflightCheck(
                name='class_balance',
                severity='warn',
                message=(
                    f'{label} has {pos} labeled positive frames (<{WARN_MIN_CROPS_PER_CLASS})'
                ),
                detail={'positive_images': pos},
            )
        )
    else:
        checks.append(
            PreflightCheck(
                name='class_balance',
                severity='ok',
                message=f'{label}: {pos} labeled positive frames',
            )
        )

    test_n = int((manifest.get('split_counts') or {}).get('test') or 0)
    if test_n < MIN_TEST_CROPS_PER_CLASS:
        checks.append(
            PreflightCheck(
                name='test_holdout',
                severity='block' if test_n == 0 else 'warn',
                message=(
                    f'Single-class test split has {test_n} frames '
                    f'(<{MIN_TEST_CROPS_PER_CLASS}). Refreeze the test holdout.'
                ),
                detail={'test_frames': test_n},
            )
        )
    else:
        checks.append(
            PreflightCheck(
                name='test_holdout',
                severity='ok',
                message=f'Single-class test split: {test_n} frames',
            )
        )


def append_label_scan_checks(
    checks: list[PreflightCheck],
    spec: TrainJobSpec,
    single_class_manifest: dict[str, Any],
    is_single_class: bool,
) -> None:
    """Empty-label and region-pairing rows from a real scan of the export."""
    # ---- 6. empty-label / region-pairing (real scan, not a stub) --------
    # Both used to be hardcoded to 'ok' with no scan ever run. Single-class
    # exports are handled by their own additive branch — background/negative
    # frames are a legitimate, expected empty-label case there (accounted
    # for via the manifest's own counts), and there are no parent item
    # boxes to pair against by construction.
    if is_single_class:
        positive = int(single_class_manifest.get('positive_images') or 0)
        total_single_class_images = int(single_class_manifest.get('total_images') or 0) or None
        background_note = (
            f' ({total_single_class_images - positive} background/negative frames)'
            if total_single_class_images is not None
            else ''
        )
        checks.append(
            PreflightCheck(
                name='empty_labels',
                severity='ok',
                message=(
                    f'single-class export: {positive} positive frames{background_note} — '
                    'background/negative frames are expected here, not scanned as '
                    "'empty labels'"
                ),
            )
        )
        checks.append(
            PreflightCheck(
                name='region_pairing',
                severity='ok',
                message=(
                    'not applicable for this dataset kind (a single-class export '
                    'has no parent item boxes by construction)'
                ),
            )
        )
    else:
        from src.services.training.preflight_scan import scan_export_labels

        scan = (
            scan_export_labels(Path(spec.dataset_export_dir), include_classes=spec.include_classes)
            if spec.dataset_export_dir
            else None
        )
        if scan is None or scan.status == 'unknown':
            reason = scan.reason if scan else 'no dataset_export_dir on this spec'
            checks.append(
                PreflightCheck(
                    name='empty_labels',
                    severity='unknown',
                    message=f'could not scan label files: {reason}',
                )
            )
            checks.append(
                PreflightCheck(
                    name='region_pairing',
                    severity='unknown',
                    message=f'could not scan label files: {reason}',
                )
            )
        else:
            if scan.total_images > 0 and scan.empty_label_images == scan.total_images:
                checks.append(
                    PreflightCheck(
                        name='empty_labels',
                        severity='block',
                        message=(
                            f'every one of {scan.total_images} images has 0 label rows '
                            'after the include_classes filter — 0 training rows would '
                            'survive'
                        ),
                        detail={
                            'total_images': scan.total_images,
                            'empty_label_images': scan.empty_label_images,
                        },
                    )
                )
            elif scan.empty_label_images > 0:
                checks.append(
                    PreflightCheck(
                        name='empty_labels',
                        severity='warn',
                        message=(
                            f'{scan.empty_label_images}/{scan.total_images} images have '
                            '0 label rows after the include_classes filter'
                        ),
                        detail={
                            'total_images': scan.total_images,
                            'empty_label_images': scan.empty_label_images,
                        },
                    )
                )
            else:
                checks.append(
                    PreflightCheck(
                        name='empty_labels',
                        severity='ok',
                        message=f'all {scan.total_images} images have at least one label row',
                    )
                )

            if scan.region_boxes == 0:
                checks.append(
                    PreflightCheck(
                        name='region_pairing',
                        severity='ok',
                        message='no region boxes in this export/subset',
                    )
                )
            elif scan.unpaired_region_boxes > 0:
                checks.append(
                    PreflightCheck(
                        name='region_pairing',
                        severity='warn',
                        message=(
                            f'{scan.unpaired_region_boxes}/{scan.region_boxes} region '
                            'boxes have no matching parent item box in the same image'
                        ),
                        detail={
                            'region_boxes': scan.region_boxes,
                            'unpaired_region_boxes': scan.unpaired_region_boxes,
                        },
                    )
                )
            else:
                checks.append(
                    PreflightCheck(
                        name='region_pairing',
                        severity='ok',
                        message=f'all {scan.region_boxes} region boxes are paired',
                    )
                )
