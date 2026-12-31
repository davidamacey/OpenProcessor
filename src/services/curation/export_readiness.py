"""Export readiness: refuse an export with nothing in it, and judge the manifest of an export for
a training preflight.

``POST /export/yolo`` used to write (and flip ``current`` to) an empty dataset when no item was
exportable. An export records its own id (``dataset_export_id`` in its manifest, the key of its
``dataset_exports`` row); label edits *after* an export deliberately do not make it stale: exports
are snapshots, and retraining on an older snapshot is a supported workflow
(``GET /export/datasets``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from src.db.repos.export_counts import count_exportable
from src.db.session import project_tx
from src.services.curation.dataset_thresholds import (
    MIN_TRAIN_INSTANCES_PER_CLASS,
    MIN_VAL_INSTANCES_PER_CLASS,
)
from src.services.curation.export_choice import resolve_export_choice


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.item_filter import ItemFilter
    from src.domain.list_totals import Total

Severity = Literal['ok', 'warn', 'block', 'unknown']
CheckResult = tuple[Severity, str, dict[str, Any]]


_SPLIT_WORDS = {'train': 'for training', 'val': 'for validation'}

NO_VALIDATED_ITEMS_REASON = (
    'No object has a label that a person has checked and kept. Check some labels before exporting'
)


DETECTORS_OFF_REASON = (
    'Every labeled object belongs to a detector that is switched off for training.'
)


def no_pictures_reason(count: int) -> str:
    """Why an export none of whose ``count`` pictures could be copied is refused."""
    return (
        f'no image could be found or copied ({count:,} tried). Check that the source folders '
        'and kept originals are available, then export again'
    )


def images_not_copied_warning(count: int) -> str | None:
    """The served words of an export that left ``count`` images out; ``None`` when it left none."""
    if not count:
        return None
    noun = 'image' if count == 1 else 'images'
    return (
        f'{count:,} {noun} could not be found or copied and {"is" if count == 1 else "are"} not '
        'in this export. It was not made the current export, so training does not use it by '
        'default. Make the files available and export again, or pick this export on the Train '
        'page to train without them.'
    )


@dataclass(frozen=True)
class ExportReadiness:
    """What a new export would hold: ``objects`` (counted to the guard's cap) and the served
    ``reasons`` it would be refused (empty when exportable)."""

    objects: Total
    reasons: list[str]


async def export_readiness_now(
    session: AsyncSession, project_id: uuid.UUID, item_filter: ItemFilter | None = None
) -> ExportReadiness:
    """What an export started now would write, from the selection the export itself reads
    (:func:`~src.db.repos.export_counts.count_exportable`) with the project's saved training-set
    choice, in one transaction. When the choice empties a cohort that would not be empty without
    it, the reason says so instead of "validate labels". Covers the pre-scan refusal only; reasons
    that need the rows (no box, unregistered class, fully-labeled filter) are still raised by the
    export itself. A saved choice that does not parse raises ``TrainingChoiceInvalidError``."""
    async with project_tx(session, project_id):
        choice = await resolve_export_choice(session, project_id, None)
        total = await count_exportable(
            session, project_id, item_filter, excluded_detector_ids=choice.analyser_ids
        )
        if total.n:
            return ExportReadiness(total, [])
        if choice.analyser_ids:
            without = await count_exportable(
                session, project_id, item_filter, cap=1, excluded_detector_ids=()
            )
            if without.n:
                return ExportReadiness(total, [DETECTORS_OFF_REASON])
    return ExportReadiness(total, [NO_VALIDATED_ITEMS_REASON])


class NothingToExportError(Exception):
    """No item survived the export's selection; ``str(exc)`` says why."""


def export_size_check(manifest: dict[str, Any]) -> CheckResult:
    """``(severity, message, detail)`` for the ``export_not_empty`` preflight row."""
    if not manifest:
        return 'unknown', 'no readable manifest.json in the export directory', {}
    count = manifest.get('image_count')
    if not isinstance(count, int):
        splits = manifest.get('split_counts') or {}
        values = [v for v in splits.values() if isinstance(v, int)]
        count = sum(values) if values else None
    detail = {'image_count': count}
    if count is None:
        return 'unknown', 'export manifest records no image count', detail
    if count == 0:
        return 'block', 'export contains 0 images — nothing to train on', detail
    return 'ok', f'export contains {count:,} images', detail


_TRAINING_SPLITS = ('train', 'val')


def export_splits_check(manifest: dict[str, Any]) -> CheckResult:
    """``(severity, message, detail)`` for the ``export_splits_nonempty`` row.

    Blocks when the export has no instance in ``train`` or in ``val`` —
    a run needs both, and a non-empty export can still have neither (every
    item in ``test``).
    """
    splits = manifest.get('split_counts')
    if not isinstance(splits, dict) or not all(
        isinstance(splits.get(s), int) for s in _TRAINING_SPLITS
    ):
        return 'unknown', 'export manifest records no train/val split counts', {}
    counts = {s: int(v) for s, v in splits.items() if isinstance(v, int)}
    empty = [s for s in _TRAINING_SPLITS if counts[s] <= 0]
    detail = {'split_counts': counts, 'empty_splits': empty}
    summary = ', '.join(f'{s}={n:,}' for s, n in counts.items())
    if empty:
        names = ' and '.join(repr(s) for s in empty)
        return (
            'block',
            (
                f'export has 0 images in {names} ({summary}); training needs both train and val. '
                'Re-export once there are enough non-holdout validated items.'
            ),
            detail,
        )
    return 'ok', f'export has train and val images ({summary})', detail


def export_class_split_check(
    manifest: dict[str, Any], judged_classes: Sequence[int] | None
) -> CheckResult:
    """``(severity, message, detail)`` for the ``export_class_split_coverage`` row.

    Judges the classes the run trains on — ``judged_classes`` (registry ids; the preflight passes
    the ones it judges for the balance row, an empty list judges none), else every class in the
    export — against the manifest's ``class_split_counts``: fewer than :data:`MIN_TRAIN_INSTANCES_PER_CLASS`
    train or :data:`MIN_VAL_INSTANCES_PER_CLASS` val instances blocks. An
    ``include_classes`` id the export doesn't have is left to the
    ``include_classes_resolvable`` check.
    """
    rows = manifest.get('class_split_counts')
    if not isinstance(rows, list):
        return (
            'unknown',
            (
                'export manifest records no per-class split counts (exported before they were '
                'recorded); re-export to check per-class train/val coverage'
            ),
            {},
        )
    wanted = None if judged_classes is None else set(judged_classes)
    if wanted is not None and not wanted:
        return (
            'ok',
            'no class has a checked object yet, so there is nothing to split',
            {'classes': [], 'judged_classes': 0},
        )
    judged = [
        r for r in rows if isinstance(r, dict) and (wanted is None or r.get('class_id') in wanted)
    ]
    minimums = {'train': MIN_TRAIN_INSTANCES_PER_CLASS, 'val': MIN_VAL_INSTANCES_PER_CLASS}
    gaps: list[dict[str, Any]] = []
    for row in judged:
        missing = [s for s in _TRAINING_SPLITS if int(row.get(s) or 0) < minimums[s]]
        if missing:
            gaps.append(
                {
                    'class_id': row.get('class_id'),
                    'class_name': row.get('class_name'),
                    'train': int(row.get('train') or 0),
                    'val': int(row.get('val') or 0),
                    'test': int(row.get('test') or 0),
                    'missing_splits': missing,
                }
            )
    detail = {
        'classes': gaps,
        'judged_classes': len(judged),
        'min_train_per_class': MIN_TRAIN_INSTANCES_PER_CLASS,
        'min_val_per_class': MIN_VAL_INSTANCES_PER_CLASS,
    }
    if gaps:
        listed = '; '.join(
            f'{g["class_name"]} ('
            + ', '.join(f'{g[s]} {_SPLIT_WORDS[s]}' for s in g['missing_splits'])
            + ')'
            for g in gaps
        )
        return (
            'block',
            (
                f'{len(gaps)} {"class" if len(gaps) == 1 else "classes"} this run trains on '
                f'{"is" if len(gaps) == 1 else "are"} below the minimum of '
                f'{MIN_TRAIN_INSTANCES_PER_CLASS} training and {MIN_VAL_INSTANCES_PER_CLASS} '
                f'validation examples: {listed}. Check more items for them, or leave them out '
                'of the export, then export again.'
            ),
            detail,
        )
    return (
        'ok',
        (
            f'All {len(judged)} {"class" if len(judged) == 1 else "classes"} this run trains on '
            'have training and validation examples'
        ),
        detail,
    )


def export_unlabeled_objects_check(manifest: dict[str, Any]) -> CheckResult:
    """``(severity, message, detail)`` for the ``export_unlabeled_objects`` row.

    Warns when exported images also hold objects the export did not label
    (unreviewed, or on a class with no dense id) — the detector learns
    those as background. Never blocks: exporting partially labeled frames
    is the default policy, and ``require_fully_labeled_images`` is the
    opt-out. ``unknown`` for an export that predates these counts.
    """
    unlabeled = manifest.get('unlabeled_items_on_exported_images')
    images_with = manifest.get('images_with_unlabeled_items')
    detail = {
        'image_count': manifest.get('image_count'),
        'unlabeled_items_on_exported_images': unlabeled,
        'images_with_unlabeled_items': images_with,
        'require_fully_labeled_images': manifest.get('require_fully_labeled_images'),
        'images_dropped_not_fully_labeled': manifest.get('images_dropped_not_fully_labeled'),
    }
    if not isinstance(unlabeled, int) or not isinstance(images_with, int):
        return (
            'unknown',
            (
                'export manifest records no unlabeled-object counts (exported before per-image '
                'labels); re-export to check for partially labeled images'
            ),
            detail,
        )
    if unlabeled == 0:
        return 'ok', 'every object on every exported image is labeled', detail
    total = detail['image_count']
    of_total = f'/{total:,}' if isinstance(total, int) else ''
    return (
        'warn',
        (
            f'{images_with:,}{of_total} exported image(s) hold {unlabeled:,} unlabeled object(s) '
            '(unreviewed, or on a class this export leaves out). Training learns an unlabeled '
            'object in a training image as background. Review them, or re-export with '
            'require_fully_labeled_images=true to leave those images out.'
        ),
        detail,
    )


__all__ = [
    'DETECTORS_OFF_REASON',
    'NO_VALIDATED_ITEMS_REASON',
    'CheckResult',
    'ExportReadiness',
    'NothingToExportError',
    'Severity',
    'export_class_split_check',
    'export_readiness_now',
    'export_size_check',
    'export_splits_check',
    'export_unlabeled_objects_check',
]
