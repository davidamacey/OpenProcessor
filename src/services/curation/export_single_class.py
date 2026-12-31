"""Single-class / class-subset YOLO dataset export with an integrity envelope.

The counterpart to :mod:`src.services.curation.export`'s
:class:`~src.services.curation.export.GenericYoloExportService`, which
exports the *whole* registry as a multi-class detection dataset. This
module answers the narrower question a focused detector-training cycle
asks: **"give me a dataset for these specific class(es), and prove to me
afterwards exactly what was in it."**

Two things make it a distinct capability rather than a flag on the
multi-class exporter:

1. **A narrowed vocabulary needs real backgrounds.** A detector trained
   on one class out of eighty must learn to *not* fire on the other
   seventy-nine. So alongside positives this exporter deliberately emits
   label-free background frames — and prioritises the ones where a
   detector already fired and a human said "no" (``false_positive``
   regions), which are the hard negatives worth the most per image.
   Generic empty frames are added only as a small
   ``empty_bg_ratio``-scaled sample so they can't swamp the positives.
2. **A stronger integrity envelope.** ``dataset_sha`` hashes the actual
   written label *content* (not just the set of item ids), and
   ``frozen_test_sha`` hashes the test split's on-disk identity, so
   "the test set never changed between these two runs" is a checkable
   claim rather than a convention. The current-export symlink is flipped
   atomically, so a trainer resolving it mid-export never sees a
   half-written dataset.

Everything else is shared with the multi-class exporter rather than
reimplemented: the class-balanced cap
(:func:`~src.services.curation.export_support.even_stratified_sample`),
the group-aware deterministic splitter
(:func:`~src.services.curation.export_split.stratified_split`), the
near-duplicate frame collapse
(:func:`~src.services.near_duplicates.collapse.collapse_near_duplicates`),
the resize worker and the atomic-write primitives.

**Nothing here is domain-specific.** Which classes to export, what the
region vocabulary is called, where the output lands — all of it comes
from :class:`SingleClassExportProfile` and the call's arguments. Region
states are read through :class:`~src.config.region_state.RegionStatus`.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import shutil
from collections import defaultdict
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from src.config import CurationConfig, get_curation_config
from src.core.logging import get_logger
from src.domain.class_registry import snapshot_of
from src.services.classes.registry import ClassRegistry, get_class_registry
from src.services.curation.export_current import (
    current_folder,
    discard_build,
    flip_current,
    publish_export,
)
from src.services.curation.export_models import (
    DATA_YAML_FILENAME,
    MANIFEST_FILENAME,
    STRATUM_MAP_FILENAME,
    SingleClassExportProfile,
    SingleClassExportResult,
    SplitCounts,
)
from src.services.curation.export_readiness import NothingToExportError, no_pictures_reason
from src.services.curation.export_single_class_rows import ImageMode, RowCollector, _FrameRow
from src.services.curation.export_split import (
    SplitStats,
    pins_from_rows,
    stratified_split_with_stats,
)
from src.services.curation.export_support import (
    _code_sha,
    atomic_write_text,
    claim_export_dir,
    even_stratified_sample,
    export_path,
    export_store,
    exports_key,
    frozen_test_sha_of,
    has_picture,
    label_content_sha,
    plan_picture,
    source_frozen_test_sha,
)
from src.services.curation.export_test_split import eval_summary
from src.services.curation.export_writers import (
    copy_single_class_images,
    render_data_yaml,
    render_label,
    single_class_id_map,
    write_class_registry,
    write_label_stats_from_disk,
    write_plate_text,
)
from src.services.near_duplicates.collapse import collapse_near_duplicates as collapse_rows


if TYPE_CHECKING:
    from pathlib import Path

    from src.services.classes.registry import RegistryDoc
    from src.services.curation.export_source import ExportSource


logger = get_logger(__name__)


class SingleClassExportService:
    """Builds a narrowed-vocabulary YOLO dataset with an integrity envelope."""

    def __init__(
        self,
        *,
        source: ExportSource,
        profile: SingleClassExportProfile,
        config: CurationConfig | None = None,
        registry: ClassRegistry | None = None,
        max_image_workers: int = 4,
    ) -> None:
        self.source = source
        self.profile = profile
        self.config = config or get_curation_config()
        self.registry = registry or get_class_registry()
        self.max_image_workers = max_image_workers
        self.collector = RowCollector(source, profile=profile)

    # ----------------------------------------------------------------- public

    async def export(
        self,
        *,
        export_name: str | None = None,
        version_tag: str = '',
        seed: int = 42,
        skip_test_split: bool = False,
        empty_bg_ratio: float = 0.1,
        max_positive_images: int | None = None,
        collapse_near_duplicates: bool = False,
        image_mode: ImageMode = 'whole_frame',
        img_max_side: int = 1280,
        copy_images: bool = True,
        include_plate_text: bool = False,
    ) -> SingleClassExportResult:
        """Materialize the dataset and return its integrity envelope.

        Args:
            export_name: Folder name under the profile's exports folder.
                ``None`` = a timestamped folder.
            version_tag: Free-form tag recorded in the manifest.
            seed: RNG seed for both the cap sample and the split, so
                recording it makes the export re-derivable.
            skip_test_split: Emit only train/val, for quick iteration.
                Waives the frozen test-holdout pin, so ``frozen_test_sha``
                comes back empty — an export made this way is explicitly
                not comparable against one that has a test split.
            empty_bg_ratio: Label-free frames to add as a fraction of
                positives (``0.1`` = one per ten). Hard negatives are kept
                in full regardless and are not counted against this.
            max_positive_images: Cap on positive frames, applied as an
                even round-robin over strata so a rare stratum survives
                the cap intact. ``None`` = every positive.
            collapse_near_duplicates: Keep one source frame per dedup group of
                the project's current near-duplicate run before the split, so a
                burst of near-identical frames neither inflates the dataset nor
                leaks across splits. Refuses when the project has no current run.
            image_mode: ``'whole_frame'`` writes the full source frame —
                the distribution a deployed detector actually sees.
                ``'item_crop'`` writes the parent item's crop with the
                region re-projected into crop coordinates, for the second
                stage of a detect-then-crop pipeline. Only meaningful when
                the profile's ``box_source`` is ``'region'``.
            img_max_side: Longest output side in px, aspect preserved and
                never padded — the normalized labels stay valid because a
                letterbox offset would silently shift every box.
            copy_images: Write image pixels. ``False`` writes labels and
                artifacts only (fast dry run).
            include_plate_text: Write ``plate_text.jsonl`` next to the labels, one line
                per exported region box with its class name and its reading of plate text
                (``box_id``, ``text``, ``tier``, ``reader``, ``agreement``). Off by default: with
                it off no reading reaches any exported file. Only for ``box_source='region'``.

        Raises:
            PlateTextOffError: ``include_plate_text`` while the project's effective mode
                of plate text is ``off``.
        """
        self._validate(image_mode, include_plate_text=include_plate_text)
        if include_plate_text:
            await self.source.require_plate_text_admitted()
        started = datetime.now(UTC)

        export_id = await self.source.new_export_id()
        registry_doc = await self.registry.snapshot()
        names = self._resolve_class_names(registry_doc)
        self.collector.class_names = frozenset(names)
        rows = await self.collector.collect(
            registry=snapshot_of(registry_doc.classes),
            image_mode=image_mode,
            empty_bg_ratio=empty_bg_ratio,
            seed=seed,
            include_plate_text=include_plate_text,
        )
        if not rows:
            raise NothingToExportError(
                f'no item matches class ids {list(self.profile.class_ids)} '
                f'with box_source={self.profile.box_source!r}; nothing to export'
            )
        rng = random.Random(seed)  # nosec B311 - reproducible sampling, not cryptography
        rows = self._select(
            rows,
            rng=rng,
            empty_bg_ratio=empty_bg_ratio,
            max_positive_images=max_positive_images,
        )
        sampling_mode = 'stratified_even' if max_positive_images is not None else 'all'

        dedup_stats: dict[str, Any] = {'enabled': False}
        if collapse_near_duplicates:
            rows, dedup_stats = await collapse_rows(rows)

        export_key = claim_export_dir(
            self._exports_key(),
            self._exports_key(export_name) if export_name else None,
            started,
        )
        resolved_dir = export_path(export_key, write=True)
        try:
            for split in ('train', 'val', 'test'):
                (resolved_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
                (resolved_dir / 'labels' / split).mkdir(parents=True, exist_ok=True)

            splits, split_stats = self._assign_splits(
                rows, seed=seed, skip_test_split=skip_test_split
            )
            # The pictures first: only a frame whose picture is there gets a label file.
            image_jobs = {}
            if copy_images:
                image_jobs = {
                    r.item_id: plan_picture(
                        r.image_path,
                        resolved_dir / 'images' / splits[r.item_id],
                        r.item_id,
                        r.image_id,
                        suffix='.jpg',
                        box=r.crop_norm,
                    )
                    for r in rows
                }
            image_copy_stats = await copy_single_class_images(
                [job for job in image_jobs.values() if job is not None],
                max_workers=self.max_image_workers,
                img_max_side=img_max_side,
                copy_images=copy_images,
            )
            selected_count = len(rows)
            if copy_images:
                rows = [r for r in rows if has_picture(image_jobs[r.item_id])]
            images_not_copied = selected_count - len(rows)
            if selected_count and not rows:
                await asyncio.to_thread(shutil.rmtree, resolved_dir)
                raise NothingToExportError(no_pictures_reason(selected_count))

            n_pos = sum(1 for r in rows if r.is_positive)
            n_bg = len(rows) - n_pos
            n_hard_neg = sum(1 for r in rows if not r.is_positive and r.is_hard_negative)
            if n_pos == 0:
                # A background-only dataset cannot train a detector. Surface it
                # loudly here AND in the manifest, so an operator notices before
                # committing GPU hours to a doomed run.
                logger.warning(
                    'single_class_export_zero_positives',
                    background_images=n_bg,
                    hard_negative_images=n_hard_neg,
                )
            counts, stratum_distribution = self._write_labels(rows, splits, resolved_dir)

            atomic_write_text(
                resolved_dir / STRATUM_MAP_FILENAME,
                json.dumps({r.item_id: r.stratum for r in rows}, indent=2, sort_keys=True),
            )
            data_yaml_path = resolved_dir / DATA_YAML_FILENAME
            data_yaml_path.write_text(render_data_yaml(resolved_dir, names))
            write_class_registry(resolved_dir, names, profile=self.profile, registry=registry_doc)
            if include_plate_text:
                write_plate_text(resolved_dir, rows, splits, names)
            write_label_stats_from_disk(resolved_dir, names)

            dataset_sha = await asyncio.to_thread(label_content_sha, resolved_dir, names)
            frozen_test_sha = await asyncio.to_thread(frozen_test_sha_of, resolved_dir)
            test_label_sha = await asyncio.to_thread(
                label_content_sha, resolved_dir, None, truncate=16, split='test'
            )
            test_split = await asyncio.to_thread(
                eval_summary, resolved_dir, names, single_class_id_map(self.profile, registry_doc)
            )
            finished = datetime.now(UTC)

            manifest = {
                'dataset_kind': self.profile.dataset_kind,
                'version_tag': version_tag,
                'started_at': started.isoformat(),
                'finished_at': finished.isoformat(),
                'exported_at': finished.isoformat(),
                'class_count': len(names),
                'class_name': names[0] if len(names) == 1 else '',
                'class_names': names,
                'class_ids': list(self.profile.class_ids),
                'eval_summary': test_split,
                'excluded_detectors': list(self.collector.excluded_detectors),
                'box_source': self.profile.box_source,
                'image_mode': image_mode,
                'img_max_side': img_max_side,
                'empty_bg_ratio': empty_bg_ratio,
                'max_positive_images': max_positive_images,
                'sampling_mode': sampling_mode,
                'seed': seed,
                'group_key': 'image_id',
                'dedup': dedup_stats,
                'positive_images': n_pos,
                'background_images': n_bg,
                'false_positive_background_images': n_hard_neg,
                'negative_frames_skipped_partial': self.collector.negatives_skipped,
                'positives_zero_warning': n_pos == 0,
                'dataset_sha': dataset_sha,
                'frozen_test_sha': frozen_test_sha,
                'test_label_sha': test_label_sha,
                'code_sha': _code_sha(),
                'split_counts': counts.to_dict(),
                'stratum_distribution': dict(sorted(stratum_distribution.items())),
                'stratum_count': len(stratum_distribution),
                'image_count': counts.train + counts.val + counts.test,
                'image_copy': image_copy_stats,
                'images_not_copied': images_not_copied,
                # that the readings were asked for, never a reading
                'include_plate_text': include_plate_text,
                **split_stats.to_manifest(self.profile.split_mode),
                **self._source_frozen_manifest(rows, splits),
                'dataset_export_id': str(export_id),
            }
            manifest_path = resolved_dir / MANIFEST_FILENAME
            manifest_text = json.dumps(manifest, indent=2, sort_keys=True)
            atomic_write_text(manifest_path, manifest_text)
            # With a bucket the finished folder is sent once, whole, manifest last; the pointer
            # flips only after that. A local store built it in place.
            await asyncio.to_thread(
                publish_export, resolved_dir, export_key, replace=bool(export_name)
            )
            # The photos the export holds (a sampled-out photo is not one; a negative frame is).
            await self.source.record_export(
                export_id,
                kind='single_class',
                class_names=names,
                manifest_sha256=hashlib.sha256(manifest_text.encode()).hexdigest(),
                artifact_prefix=export_key,
                split_seed=seed,
                photo_keys={r.photo_key for r in rows if r.photo_key is not None},
            )

            # An export with pictures missing never becomes the one a training reads by default.
            if not images_not_copied:
                await asyncio.to_thread(
                    flip_current,
                    export_store(),
                    self._exports_key(self.profile.current_link_name),
                    resolved_dir.name,
                )

            logger.info(
                'single_class_export_done',
                export_dir=str(resolved_dir),
                positive_images=n_pos,
                background_images=n_bg,
                **counts.to_dict(),
            )
            return SingleClassExportResult(
                export_dir=str(resolved_dir),
                version_tag=version_tag,
                dataset_sha=dataset_sha,
                frozen_test_sha=frozen_test_sha,
                split_counts=counts,
                image_count=counts.train + counts.val + counts.test,
                class_count=len(names),
                positive_images=n_pos,
                background_images=n_bg,
                started_at=started.isoformat(),
                finished_at=finished.isoformat(),
                images_not_copied=images_not_copied,
            )
        finally:
            await asyncio.to_thread(discard_build, resolved_dir)

    # ------------------------------------------------------------- validation

    def _validate(self, image_mode: str, *, include_plate_text: bool) -> None:
        if image_mode not in ('whole_frame', 'item_crop'):
            msg = f'image_mode must be whole_frame|item_crop, got {image_mode!r}'
            raise ValueError(msg)
        if self.profile.box_source not in ('item', 'region'):
            msg = f'box_source must be item|region, got {self.profile.box_source!r}'
            raise ValueError(msg)
        if include_plate_text and self.profile.box_source != 'region':
            msg = "include_plate_text is only valid with box_source='region' (an item's own box has no reading)"
            raise ValueError(msg)
        if self.profile.box_source == 'item':
            if not self.profile.class_ids:
                msg = "box_source='item' requires a non-empty profile.class_ids"
                raise ValueError(msg)
            if image_mode == 'item_crop':
                # The item's own box IS the label, so cropping to it would
                # make every label the full image -- a degenerate dataset.
                msg = "image_mode='item_crop' is only valid with box_source='region'"
                raise ValueError(msg)

    def _exports_key(self, *parts: str) -> str:
        return exports_key(self.profile.name, *parts)

    def _resolve_class_names(self, registry: RegistryDoc) -> list[str]:
        """Dataset class names, ordered to match the dense label ids."""
        if self.profile.box_source == 'region':
            return [self.profile.region_class_name]
        by_id = {c.class_id: c.class_name for c in registry.classes}
        return [by_id.get(cid, str(cid)) for cid in self.profile.class_ids]

    # ---------------------------------------------------------------- select

    def _select(
        self,
        rows: list[_FrameRow],
        *,
        rng: random.Random,
        empty_bg_ratio: float,
        max_positive_images: int | None,
    ) -> list[_FrameRow]:
        """Cap positives evenly; keep every hard negative; sample the rest.

        The cap runs as an even round-robin over strata rather than a flat
        random cut, so a smaller dataset version still represents every
        labeled stratum instead of letting the biggest ones eat the budget.
        """
        positives = [r for r in rows if r.is_positive]
        backgrounds = [r for r in rows if not r.is_positive]
        if max_positive_images is not None and len(positives) > max_positive_images:
            positives = even_stratified_sample(
                positives, max_positive_images, lambda r: r.stratum, rng
            )
        hard_negatives = [r for r in backgrounds if r.is_hard_negative]
        empties = [r for r in backgrounds if not r.is_hard_negative]
        rng.shuffle(empties)
        n_empty = round(len(positives) * max(0.0, empty_bg_ratio))
        return positives + hard_negatives + empties[:n_empty]

    # ----------------------------------------------------------------- split

    def _source_frozen_manifest(
        self, rows: list[_FrameRow], splits: dict[str, str]
    ) -> dict[str, str]:
        """``source_frozen_test_sha`` when any test row came from an import
        (see :func:`~src.services.curation.export_support.source_frozen_test_sha`)."""
        test_rows = [r for r in rows if splits[r.item_id] == 'test']
        sha = source_frozen_test_sha(
            (r.import_source_stem for r in test_rows), (r.item_id for r in test_rows)
        )
        return {'source_frozen_test_sha': sha} if sha else {}

    def _assign_splits(
        self, rows: list[_FrameRow], *, seed: int, skip_test_split: bool
    ) -> tuple[dict[str, str], SplitStats]:
        """Group-aware stratified split over the shared splitter.

        Strata are this exporter's human-readable stratum strings, mapped
        to stable ordinals (sorted, so the mapping depends only on which
        strata exist and never on scroll order) because the shared splitter
        stratifies on an integer ``class_id``. Grouping on ``image_id``
        keeps every row of one source frame in the same split.
        """
        ordinals = {key: i for i, key in enumerate(sorted({r.stratum for r in rows}))}
        for row in rows:
            row.class_id = ordinals[row.stratum]
        if skip_test_split:
            # Absorb the test share into train and drop the holdout pin, so
            # the caller gets train/val only. frozen_test_sha comes back
            # empty for such a run -- see export()'s docstring.
            for row in rows:
                row.has_test_crop = False
            train_ratio, val_ratio = 0.89, 0.11
        else:
            train_ratio, val_ratio = self.profile.train_ratio, self.profile.val_ratio
        splits, stats = stratified_split_with_stats(
            rows,
            seed=seed,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            group_key='image_id',
            pinned=pins_from_rows(rows, self.profile.split_mode),
        )
        if skip_test_split:
            splits = {k: ('train' if v == 'test' else v) for k, v in splits.items()}
        return splits, stats

    # ----------------------------------------------------------------- write

    def _write_labels(
        self, rows: list[_FrameRow], splits: dict[str, str], export_dir: Path
    ) -> tuple[SplitCounts, dict[str, dict[str, int]]]:
        counts = SplitCounts()
        distribution: dict[str, dict[str, int]] = defaultdict(
            lambda: {'train': 0, 'val': 0, 'test': 0}
        )
        for row in rows:
            split = splits[row.item_id]
            label_path = export_dir / 'labels' / split / f'{row.item_id}.txt'
            label_path.write_text(render_label(row.boxes), encoding='utf-8')
            setattr(counts, split, getattr(counts, split) + 1)
            distribution[row.stratum][split] += 1
        return counts, dict(distribution)


def resolve_current_single_class_dir(profile: SingleClassExportProfile) -> Path:
    """A profile's current export folder, found through its own ``current`` link (symlink or, with a
    bucket, pointer object; see :func:`~src.services.curation.export.resolve_current_export_dir`).

    Scoped to the profile's own output root — never the multi-class
    export root, so the two exports can never be confused for each other.

    Raises:
        FileNotFoundError: this profile has never produced an export.
    """
    return current_folder(exports_key(profile.name, profile.current_link_name))
