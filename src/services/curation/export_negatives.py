"""Imported reviewed-negative frames, for both exporters.

A dataset import records a frame whose label file existed and was empty as
``label_state = 'negative'`` on its photo's provenance, with ``negative_for``
naming the classes the dataset's author looked for and did not find. A
negative says "none of THESE", nothing more, so each exporter decides for
itself whether the frame is a valid background for the classes it exports:

* the multi-class exporter needs ``negative_for`` to cover EVERY class that
  has objects in the export (a frame negative only for ``car`` may hold
  unlabeled trucks and must not become a false background);
* the single-class exporter needs the exported class (or any of the
  subset's classes) in ``negative_for``.

``negative_for`` holds names with no class id, so each is read through the
registry first (:func:`current_negative_names`): a renamed class keeps its
negatives, and a frame with a name whose class cannot be told is left out.

The manifest reads them in one statement (``write_export_manifest``), so the two can never
disagree about what a negative frame is.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.services.curation.export_images import image_file_stem
from src.services.curation.export_split import SPLITS
from src.services.curation.export_support import ImageJob, _resolve_source_path, hash_split


if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from src.domain.results import RegistrySnapshot
    from src.services.curation.export_split import SplitMode


@dataclass(frozen=True)
class NegativeFrame:
    image_id: str
    image_path: str
    negative_for: frozenset[str]
    dataset_split: str | None = None
    import_source_stem: str | None = None
    import_stratum: str | None = None
    import_hard_negative: bool = False
    # The integer key of the photo: an export records the photos it holds by it.
    photo_key: int | None = None


def negative_frames_from_rows(rows: Iterable[dict[str, Any]]) -> list[NegativeFrame]:
    """The reviewed-negative frames of an export manifest (``read_negative_rows``), in
    ``image_id`` order: the one reading of a negative frame the multi-class exporter uses."""
    frames = {
        r['image_id']: NegativeFrame(
            image_id=r['image_id'],
            image_path=r['storage_key'],
            negative_for=frozenset(r['negative_for']),
            dataset_split=r['dataset_split'] or None,
            import_source_stem=r['source_stem'] or None,
            import_stratum=r['stratum'] or None,
            import_hard_negative=bool(r['hard_negative']),
            photo_key=r['photo_key'],
        )
        for r in rows
    }
    return [frames[k] for k in sorted(frames)]


def current_negative_names(
    negative_for: frozenset[str], registry: RegistrySnapshot
) -> frozenset[str] | None:
    """The names the classes of a reviewed negative hold now; ``None`` when one of them cannot be
    told (a renamed class's old name that another class has had since)."""
    names = [registry.present_name(name, None) for name in negative_for]
    present = frozenset(name for name in names if name is not None)
    return None if None in names else present


def plan_multi_class_negatives(
    frames: Iterable[NegativeFrame],
    *,
    registry: RegistrySnapshot,
    exported_class_names: set[str],
    already_exported: set[str],
    split_mode: SplitMode,
    seed: int,
    train_ratio: float,
    val_ratio: float,
) -> tuple[list[tuple[NegativeFrame, str]], int]:
    """``([(frame, split)], skipped_partial)`` for the multi-class exporter.

    A frame is a background only when its ``negative_for`` covers every class
    the export has objects for; one that does not, or that holds a name whose
    class cannot be told, is counted in ``skipped_partial`` (it may hold
    unlabeled objects of an uncovered class). A frame already exported with objects is left alone. The split is
    the stored one under ``keep_imported``, else (or when none is stored) the
    same hash bucket a frameless item would get.
    """
    planned: list[tuple[NegativeFrame, str]] = []
    skipped = 0
    for frame in frames:
        if frame.image_id in already_exported:
            continue
        names = current_negative_names(frame.negative_for, registry)
        if names is None or not exported_class_names <= names:
            skipped += 1
            continue
        if split_mode == 'keep_imported' and frame.dataset_split in SPLITS:
            split = str(frame.dataset_split)
        else:
            split = hash_split(frame.image_id, seed, train_ratio, val_ratio)
        planned.append((frame, split))
    return planned, skipped


def write_negative_frames(
    planned: Iterable[tuple[NegativeFrame, str]],
    *,
    labels_root: Path,
    images_root: Path,
    split_counts: Any,
    test_stems: list[tuple[str | None, str]],
    image_jobs: list[ImageJob],
    copy_images: bool,
) -> int:
    """Write one empty label file per planned frame (and queue its image
    copy); returns how many were written. ``split_counts`` is the exporter's
    per-split image counter, ``test_stems`` its ``(import_source_stem, own
    stem)`` list for ``source_frozen_test_sha``."""
    written = 0
    for frame, split in planned:
        stem = image_file_stem(frame.image_id)
        (labels_root / split / f'{stem}.txt').write_text('')
        setattr(split_counts, split, getattr(split_counts, split) + 1)
        written += 1
        if split == 'test':
            test_stems.append((frame.import_source_stem, stem))
        if copy_images:
            src_path = _resolve_source_path(frame.image_path)
            if src_path is not None:
                dest = images_root / split / f'{stem}{src_path.suffix or ".jpg"}'
                image_jobs.append(ImageJob(str(src_path), str(dest), frame.image_id))
    return written


__all__ = [
    'NegativeFrame',
    'current_negative_names',
    'negative_frames_from_rows',
    'plan_multi_class_negatives',
    'write_negative_frames',
]
