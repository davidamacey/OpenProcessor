"""Generic YOLO-format dataset export service.

Splits into two halves (see ``docs/design/curation_design_rationale.md``
for the design approach): artifact filenames, class lists and split
ratios are deployment data (an ``ExportProfile``, extracted here), while
the YOLO-format writer, split logic and manifest/checksum mechanism are
generic algorithm code that stays code. Domain-specific
whole-frame-vs-crop / near-dup-collapsing export features are
intentionally NOT reproduced here; a deployment-specific overlay can
extend :class:`GenericYoloExportService` directly if it needs them — the
generic curation stack ships with a thinner export path by design,
tracked as the most likely first follow-up after any such feature is
needed.

**Layout: one image, one label file, per source image.** Validated items
(one object each) are grouped by ``image_id``
(:mod:`src.services.curation.export_images`); each exported image gets one
``images/<split>/<image_id>.<ext>`` and one ``labels/<split>/<image_id>.txt``
carrying a ``cls cx cy w h`` line for every validated, non-excluded,
non-dismissed object on it. Writing a frame once per object, each copy
labeled with only that object, taught the detector that the frame's other
objects were background.

**Partial frames.** A frame can also hold objects the export does not
label (unreviewed, or on a class with no dense id). By default the frame
is exported with its validated objects labeled, and the manifest counts
the rest (``unlabeled_items_on_exported_images``,
``images_with_unlabeled_items``) so training preflight can warn that they
will be learned as background. ``require_fully_labeled_images=True``
drops such frames instead and records how many
(``images_dropped_not_fully_labeled``).

Split assignment is a deterministic, **stratified** hash-order bucket
rather than a stored crop->split mapping, so re-running an export with the
same recorded seed reproduces the same split without needing to persist
per-item split assignments anywhere. The split groups on ``image_id``, so
every object of an image lands in that image's split. An image carrying a
frozen ``test_holdout`` item always lands in the ``test`` split, honoring
whatever holdout freeze a deployment has already committed to (see
``src.services.curation.holdout``); a class with a frozen holdout splits
its other images between train and val only. The exact per-class rules
are on :func:`~src.services.curation.export_split.stratified_split`.

Dense export ids (``class_registry.json:export_id_map``) are resolved from
the live :class:`~src.services.classes.registry.ClassRegistry` at export
time and frozen into the export directory, so a subset-training request's
``include_classes`` (always expressed in REGISTRY ids) can be translated to
the dense ids that actually appear in the written label files — see
``src/services/training/preflight_scan.py`` and
``src/services/training/preflight_checks.py``, both of which read this file back.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from src.clients.s3_client import ObjectStoreError
from src.config import CurationConfig, get_curation_config
from src.core.logging import get_logger
from src.db.repos.export_reads import read_manifest_rows, read_negative_rows
from src.domain.class_registry import snapshot_of
from src.domain.item_filter import manifest_form
from src.services.classes.registry import ClassRegistry, get_class_registry
from src.services.curation.export_current import (
    current_folder,
    discard_build,
    flip_current,
    publish_export,
)
from src.services.curation.export_images import (
    copy_export_images,
    image_file_stem,
    select_export_images,
)
from src.services.curation.export_models import (
    ARTIFACT_FILENAMES,
    ExportPreview,
    ExportProfile,
    ExportResult,
)
from src.services.curation.export_negatives import (
    NegativeFrame,
    negative_frames_from_rows,
    plan_multi_class_negatives,
    write_negative_frames,
)
from src.services.curation.export_readiness import (
    NO_VALIDATED_ITEMS_REASON,
    NothingToExportError,
    no_pictures_reason,
)
from src.services.curation.export_retention import prune_exports_after_write
from src.services.curation.export_rows import dense_class_names, manifest_to_rows, to_dense_ids
from src.services.curation.export_split import (
    DEFAULT_SPLIT_GROUP_KEY,
    SplitMode,
    pins_from_rows,
    stratified_split_with_stats,
)
from src.services.curation.export_support import (
    _code_sha,
    _ExportRow,
    atomic_write_text,
    claim_export_dir,
    export_path,
    export_store,
    exports_key,
    frozen_test_sha_of,
    has_picture,
    label_content_sha,
    plan_picture,
)
from src.services.curation.export_test_split import eval_summary
from src.services.curation.export_writers import (
    class_split_rows,
    source_frozen_manifest,
    write_data_yaml,
    write_image_labels,
    write_label_stats,
    write_registry_snapshot,
)
from src.services.curation.holdout import compute_holdout_sha


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from src.domain.item_filter import ItemFilter
    from src.services.curation.export_images import _ExportImage
    from src.services.curation.export_source import ExportSource


logger = get_logger(__name__)


@dataclass
class _Selected:
    """What the shared selection of an export and its preview yields."""

    registry_file: Any
    id_map: dict[int, int]
    dropped_unregistered: dict[str, int]
    skipped_items: dict[str, int]
    images: list[_ExportImage]
    unlabeled: dict[str, int]
    selection: dict[str, Any]
    negatives: list[NegativeFrame]
    excluded_detectors: tuple[str, ...]
    """The served ids of the detectors switched off for this export (recorded in its manifest)."""


def resolve_current_export_dir() -> Path:
    """The bound project's current export folder, found through ``current`` (the symlink of a local
    store, the pointer object of a bucket: with a bucket the folder is the scratch path a reader
    downloads the export to, not a place that exists).

    Raises:
        FileNotFoundError: no current export was made yet.
    """
    return current_folder(exports_key('current'))


class GenericYoloExportService:
    """Builds a YOLO-format detection dataset from the curation items index.

    Writes one label ``.txt`` per exported source image (one line per
    object: dense export class id + normalized cx/cy/w/h), copies
    (optionally resizing) that image's pixels once into
    ``images/<split>/``, a ``data.yaml`` class map, a
    ``class_registry.json`` snapshot + dense ``export_id_map``, a
    ``label_stats.json`` per-class object count, and a ``manifest.json``
    reproducibility envelope (dataset checksum, image and object counts
    overall, per split and per class, unlabeled-object counts, split
    group key, seed, code sha, frozen-holdout sha, timestamps). Deliberately narrower than the
    reference exporter — see module docstring.
    """

    def __init__(
        self,
        source: ExportSource,
        *,
        config: CurationConfig | None = None,
        profile: ExportProfile | None = None,
        registry: ClassRegistry | None = None,
        location_policy: Callable[[], Awaitable[str]] | None = None,
        keep_last: int = 0,
    ) -> None:
        """``keep_last`` is the server setting ``exports.keep_last`` the route read: how many finished exports
        a project keeps after each export (``0`` keeps every one)."""
        self._keep_last = keep_last
        self.source = source
        # Without a policy source the GPS is stripped from byte copies (fail closed).
        self._location_policy = location_policy
        self.config = config or get_curation_config()
        self.profile = profile or ExportProfile()
        self.registry = registry or get_class_registry()

    async def export_dataset(
        self,
        *,
        export_name: str | None = None,
        version_tag: str = '',
        seed: int = 42,
        max_images: int | None = None,
        collapse_near_duplicates: bool = False,
        require_fully_labeled_images: bool = False,
        resize_mode: Literal['aspect'] | None = None,
        image_size: int = 640,
        copy_images: bool = True,
        max_image_workers: int = 4,
        split_mode: SplitMode = 'keep_imported',
        include_negative_frames: bool = True,
        item_filter: ItemFilter | None = None,
        excluded_detectors: Sequence[str] | None = None,
    ) -> ExportResult:
        """Export every validated, non-excluded, non-dismissed item as a
        multi-class YOLO detection dataset, one image + one label file per
        source image.

        Raises :class:`NothingToExportError` (before writing anything) when
        no image survives the selection: no validated item, none with an
        image, a box and a class, every one on an unregistered / deprecated
        class, or (with ``require_fully_labeled_images``) no fully labeled
        image.

        Splits are assigned per image (:func:`stratified_split` grouped on
        ``image_id``); an image carrying a frozen ``test_holdout`` item goes
        to ``test`` with all its objects. ``split_mode='keep_imported'`` (the
        default) keeps the split a dataset import filed each frame under
        (``dataset_split``); ``'recompute'`` ignores it. A frame an import
        marked a reviewed negative is written as an empty label file when
        ``include_negative_frames`` and its ``negative_for`` covers every
        class this export has objects for (see
        :mod:`~src.services.curation.export_negatives`). The manifest records
        ``split_counts`` (images per split), ``split_object_counts``
        (objects per split) and ``class_split_counts`` (objects per class
        per split).

        ``require_fully_labeled_images`` drops every image that also
        carries an unlabeled object (see
        :mod:`~src.services.curation.export_images`). Off by default: such
        an image is exported with its validated objects labeled and counted
        in ``unlabeled_items_on_exported_images`` /
        ``images_with_unlabeled_items``.

        ``item_filter`` (the shared item filter) narrows the validated items that
        are exported; the manifest records it.

        An object whose box came from a detector switched off for training is not exported and is
        ignored by its photo's accounting (like an excluded one). ``excluded_detectors`` (served
        ids) replaces the project's saved choice for this export; the manifest records the ids
        used (``excluded_detectors``). An id no detector has is
        :class:`~src.services.curation.training_set.UnknownDetectorError`.

        ``collapse_near_duplicates`` keeps one image per dedup group of the
        project's current near-duplicate run (a held-out image is preferred as the
        survivor), and the survivor keeps all its objects, via
        :func:`~src.services.near_duplicates.collapse.collapse_near_duplicates`.
        It refuses when the project has no current run.

        ``max_images`` caps the number of images via
        :func:`~src.services.curation.export_support.even_stratified_sample`
        — an even round-robin over each image's rarest class, applied after
        the partial-frame policy and dedup, so a rare class can't be
        squeezed out and the final count is exactly
        ``min(max_images, pool)``. The manifest records ``sampling_mode``
        (``'all'`` / ``'stratified_even'``).

        ``resize_mode='aspect'`` (default ``None`` = copy as-is) shrinks the
        longest side to ``image_size`` without padding, so the normalized
        labels stay valid. A letterbox pad would shift every box relative
        to the written labels, so it is refused.
        """
        if resize_mode not in (None, 'aspect'):
            msg = (
                f"resize_mode must be None or 'aspect' (labels are frame-relative): {resize_mode!r}"
            )
            raise ValueError(msg)
        started_at = datetime.now(UTC).isoformat()
        export_id = await self.source.new_export_id()
        selected = await self._select_images(
            item_filter=item_filter,
            excluded_detectors=excluded_detectors,
            require_fully_labeled_images=require_fully_labeled_images,
            collapse_near_duplicates=collapse_near_duplicates,
            max_images=max_images,
            seed=seed,
            negatives=include_negative_frames,
        )
        registry_file, id_map = selected.registry_file, selected.id_map
        images, unlabeled, selection = selected.images, selected.unlabeled, selected.selection
        dropped_unregistered, skipped_items = selected.dropped_unregistered, selected.skipped_items
        names = dense_class_names(registry_file, id_map)

        export_key = claim_export_dir(
            exports_key(), exports_key(export_name) if export_name else None, datetime.now(UTC)
        )
        resolved_export_dir = export_path(export_key, write=True)
        try:
            images_root = resolved_export_dir / 'images'
            labels_root = resolved_export_dir / 'labels'
            for split in ('train', 'val', 'test'):
                (images_root / split).mkdir(parents=True, exist_ok=True)
                (labels_root / split).mkdir(parents=True, exist_ok=True)

            # Grouped on image_id, so all of an image's objects share one split.
            split_rows = [obj for image in images for obj in image.objects]
            item_split, split_stats = stratified_split_with_stats(
                split_rows,
                seed=seed,
                train_ratio=self.profile.train_ratio,
                val_ratio=self.profile.val_ratio,
                group_key=DEFAULT_SPLIT_GROUP_KEY,
                pinned=pins_from_rows(split_rows, split_mode),
            )

            negatives: list[tuple[NegativeFrame, str]] = []
            negatives_skipped_partial = 0
            if include_negative_frames:
                negatives, negatives_skipped_partial = plan_multi_class_negatives(
                    selected.negatives,
                    registry=snapshot_of(selected.registry_file.classes),
                    exported_class_names={
                        names[o.export_class_id] for im in images for o in im.objects
                    },
                    already_exported={im.image_id for im in images},
                    split_mode=split_mode,
                    seed=seed,
                    train_ratio=self.profile.train_ratio,
                    val_ratio=self.profile.val_ratio,
                )

            # The pictures first: only an image whose picture is there gets a label file.
            image_jobs = {}
            if copy_images:
                planned = [
                    (im.image_id, im.image_path, item_split[im.objects[0].item_id]) for im in images
                ]
                planned += [(f.image_id, f.image_path, split) for f, split in negatives]
                image_jobs = {
                    image_id: plan_picture(
                        image_path, images_root / split, image_file_stem(image_id), image_id
                    )
                    for image_id, image_path, split in planned
                }
            image_copy_stats = await copy_export_images(
                [job for job in image_jobs.values() if job is not None],
                resize_mode=resize_mode,
                image_size=image_size,
                max_workers=max_image_workers,
                # Read once per export: a `drop` project's byte copies lose their embedded GPS.
                strip_gps=self._location_policy is None or await self._location_policy() == 'drop',
            )
            selected_images, selected_count = len(images), len(images) + len(negatives)
            if copy_images:
                images = [im for im in images if has_picture(image_jobs[im.image_id])]
                negatives = [n for n in negatives if has_picture(image_jobs[n[0].image_id])]
            images_not_copied = selected_count - len(images) - len(negatives)
            if selected_images and not images:
                await asyncio.to_thread(shutil.rmtree, resolved_export_dir)
                raise NothingToExportError(no_pictures_reason(selected_images))

            written = write_image_labels(images, item_split, names=names, labels_root=labels_root)
            negatives_written = write_negative_frames(
                negatives,
                labels_root=labels_root,
                split_counts=written.counts,
                test_stems=written.test_stems,
            )
            kept_photo_keys = {
                o.photo_key for image in images for o in image.objects if o.photo_key is not None
            }
            kept_photo_keys |= {f.photo_key for f, _ in negatives if f.photo_key is not None}

            # Computed AFTER every label file is on disk — hashes what was
            # actually written (frames, splits, boxes), plus the ordered class
            # names, not just which item ids were selected. See
            # export_support.label_content_sha.
            checksum = label_content_sha(resolved_export_dir, names, truncate=None)
            frozen_test_sha = await asyncio.to_thread(frozen_test_sha_of, resolved_export_dir)
            test_label_sha = await asyncio.to_thread(
                label_content_sha, resolved_export_dir, None, truncate=16, split='test'
            )
            finished_at = datetime.now(UTC).isoformat()

            write_data_yaml(resolved_export_dir, names)
            classes_with_objects = write_label_stats(resolved_export_dir, names, written.per_class)
            write_registry_snapshot(
                resolved_export_dir, registry_file, id_map, exported_at=finished_at
            )

            test_split = await asyncio.to_thread(eval_summary, resolved_export_dir, names, id_map)
            exported_unlabeled = [unlabeled.get(im.image_id, 0) for im in images]
            partial = {
                'require_fully_labeled_images': require_fully_labeled_images,
                'unlabeled_items_on_exported_images': sum(exported_unlabeled),
                'images_with_unlabeled_items': sum(1 for n in exported_unlabeled if n),
                'images_dropped_not_fully_labeled': selection['images_dropped_not_fully_labeled'],
            }
            manifest = {
                'version_tag': version_tag,
                'seed': seed,
                'group_key': DEFAULT_SPLIT_GROUP_KEY,
                'dataset_sha': checksum,
                'frozen_test_sha': frozen_test_sha,
                'test_label_sha': test_label_sha,
                'image_count': len(images) + negatives_written,
                'negative_images': negatives_written,
                'images_not_copied': images_not_copied,
                'negative_frames_skipped_partial': negatives_skipped_partial,
                **split_stats.to_manifest(split_mode),
                **source_frozen_manifest(written.test_stems),
                'object_count': len(written.item_ids),
                'split_counts': written.counts.to_dict(),
                'split_object_counts': written.object_counts.to_dict(),
                'class_split_counts': class_split_rows(written.per_class, id_map, names),
                'eval_summary': test_split,
                'class_count': len(names),
                'classes_with_objects': classes_with_objects,
                **partial,
                'started_at': started_at,
                'finished_at': finished_at,
                'exported_at': finished_at,
                'code_sha': _code_sha(),
                'frozen_holdout_sha': compute_holdout_sha(written.holdout_item_ids)
                if written.holdout_item_ids
                else None,
                'dedup': selection['dedup'],
                'max_images': max_images,
                'item_filter': manifest_form(item_filter),
                'excluded_detectors': list(selected.excluded_detectors),
                'sampling_mode': selection['sampling_mode'],
                'image_copy': image_copy_stats,
                'resize_mode': resize_mode,
                'dropped_unregistered_class_ids': dropped_unregistered,
                'skipped_items': skipped_items,
                # The ``dataset_exports`` row of this export (its photos, and the runs trained on it).
                'dataset_export_id': str(export_id),
            }
            manifest_path = resolved_export_dir / ARTIFACT_FILENAMES['manifest']
            manifest_text = json.dumps(manifest, indent=2)
            atomic_write_text(manifest_path, manifest_text)
            # With a bucket the finished folder is sent once, whole, manifest last; the pointer
            # flips only after that. A local store built it in place.
            await asyncio.to_thread(
                publish_export, resolved_export_dir, export_key, replace=bool(export_name)
            )
            # The photos the export holds (a sampled-out photo is not one; a negative frame is): the
            # record that says which runs a later change to a photo touches.
            await self.source.record_export(
                export_id,
                kind='yolo',
                class_names=names,
                manifest_sha256=hashlib.sha256(manifest_text.encode()).hexdigest(),
                artifact_prefix=export_key,
                split_seed=seed,
                photo_keys=kept_photo_keys,
            )

            # An export with pictures missing never becomes the one a training reads by default.
            if not images_not_copied:
                await asyncio.to_thread(
                    flip_current, export_store(), exports_key('current'), resolved_export_dir.name
                )
            await self._prune_old_exports()

            return ExportResult(
                export_dir=str(resolved_export_dir),
                version_tag=version_tag,
                dataset_sha=checksum,
                split_counts=written.counts,
                image_count=len(images) + negatives_written,
                class_count=len(names),
                classes_with_objects=classes_with_objects,
                started_at=started_at,
                finished_at=finished_at,
                object_count=len(written.item_ids),
                split_object_counts=written.object_counts,
                unlabeled_items_on_exported_images=partial['unlabeled_items_on_exported_images'],
                images_with_unlabeled_items=partial['images_with_unlabeled_items'],
                images_dropped_not_fully_labeled=partial['images_dropped_not_fully_labeled'],
                skipped_items=skipped_items,
                images_not_copied=images_not_copied,
            )
        finally:
            await asyncio.to_thread(discard_build, resolved_export_dir)

    async def _select_images(
        self,
        *,
        item_filter: ItemFilter | None,
        excluded_detectors: Sequence[str] | None,
        require_fully_labeled_images: bool,
        collapse_near_duplicates: bool,
        max_images: int | None,
        seed: int,
        negatives: bool,
    ) -> _Selected:
        """The shared selection of an export and its preview, read from one manifest (the
        reviewed-negative frames too when ``negatives``). The detector choice is resolved once,
        here, and its ids go to the manifest. Raises :class:`NothingToExportError` when no image
        survives."""
        choice = await self.source.resolve_choice(excluded_detectors)
        # The manifest is read whole and the file goes with the directory: no transaction is open
        # from here on, and the copy never reads the database.
        with tempfile.TemporaryDirectory(prefix='op-export-manifest-') as tmp:
            path = Path(tmp) / 'manifest.jsonl'
            await self.source.write_manifest(
                path,
                item_filter,
                excluded_detector_ids=choice.analyser_ids,
                negatives=negatives,
            )
            rows, skipped_items, photo_items = await asyncio.to_thread(self._load_rows, path)
            frames = negative_frames_from_rows(read_negative_rows(path)) if negatives else []
        registry_file = await self.registry.snapshot()
        rows, id_map, dropped_unregistered = to_dense_ids(rows, registry_file)
        images, unlabeled, selection = await select_export_images(
            rows,
            photo_items,
            require_fully_labeled_images=require_fully_labeled_images,
            collapse_near_duplicates=collapse_near_duplicates,
            max_images=max_images,
            seed=seed,
        )
        return _Selected(
            registry_file,
            id_map,
            dropped_unregistered,
            skipped_items,
            images,
            unlabeled,
            selection,
            frames,
            choice.ids,
        )

    async def preview_dataset(
        self,
        *,
        seed: int = 42,
        max_images: int | None = None,
        collapse_near_duplicates: bool = False,
        require_fully_labeled_images: bool = False,
        item_filter: ItemFilter | None = None,
        excluded_detectors: Sequence[str] | None = None,
    ) -> ExportPreview:
        """Count what :meth:`export_dataset` would export with these options, writing nothing.

        The same selection runs (validated rows, registered classes, the partial-frame policy,
        near-duplicate collapse, the image cap), so the counts match the export. An empty result
        is not an error here: it is the preview, with a ``warning`` naming the reason.
        """
        try:
            selected = await self._select_images(
                item_filter=item_filter,
                excluded_detectors=excluded_detectors,
                require_fully_labeled_images=require_fully_labeled_images,
                collapse_near_duplicates=collapse_near_duplicates,
                max_images=max_images,
                seed=seed,
                negatives=False,
            )
        except NothingToExportError as exc:
            return ExportPreview(0, 0, 0, 0, 0, f'Nothing would be exported: {exc}.')
        images, unlabeled, selection = selected.images, selected.unlabeled, selected.selection
        exported_unlabeled = [unlabeled.get(im.image_id, 0) for im in images]
        dropped = selection['images_dropped_not_fully_labeled']
        warning = None
        if dropped > len(images):
            warning = (
                f'Only {len(images):,} {"image" if len(images) == 1 else "images"} would be '
                f'exported; {dropped:,} are left out because they hold objects nobody has '
                'labeled. Label more, or export without this option.'
            )
        return ExportPreview(
            image_count=len(images),
            object_count=sum(len(im.objects) for im in images),
            images_dropped_not_fully_labeled=dropped,
            images_with_unlabeled_items=sum(1 for n in exported_unlabeled if n),
            unlabeled_items_on_exported_images=sum(exported_unlabeled),
            warning=warning,
        )

    @staticmethod
    def _load_rows(path: Path) -> tuple[list[_ExportRow], dict[str, int], dict[str, int]]:
        """The manifest as object rows, never capped here: truncating the list would hand the
        budget to whichever rows came first and let a rare class vanish; the cap is a
        class-balanced sample of images applied once the pool has settled. Refuses an empty
        export."""
        manifest = list(read_manifest_rows(path))
        if not manifest:
            raise NothingToExportError(NO_VALIDATED_ITEMS_REASON)
        rows, skipped_items, photo_items = manifest_to_rows(manifest)
        if not rows:
            raise NothingToExportError(
                f'{len(manifest)} validated items, but none has a box and a class id'
            )
        return rows, skipped_items, photo_items

    async def _prune_old_exports(self) -> None:
        # ST-4: best-effort keep-last prune of auto-named export dirs.
        # Never raises -- a prune failure must never fail an otherwise
        # successful export.
        try:
            await asyncio.to_thread(prune_exports_after_write, self._keep_last)
        except (OSError, ObjectStoreError) as exc:
            logger.warning('export_retention_failed', error=str(exc))
