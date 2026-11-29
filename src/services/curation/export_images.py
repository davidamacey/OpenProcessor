"""Per-image grouping for the multi-class YOLO export.

The standard YOLO layout is one image file and one label file per source
image, with one line per object on it. The exporter reads validated
*items* (one object each) from the export manifest; this module turns those
into *images*: it groups objects by ``image_id``, renders their label
lines, counts the objects on each exported image that are not labeled,
and picks the stratum an image counts toward when a ``max_images`` cap
samples images.

Why grouping matters: writing one full-frame copy per object, each
labeled with only that object, teaches a detector that every other object
in the frame is background.

**Unlabeled objects.** An object on an exported image is *unlabeled* when
it is an item on that image that the export does not write a line for —
not validated yet, validated on a class the export has no dense id for
(unregistered or deprecated), or validated without a usable box. It is
still in the pixels, so training learns it as background. Items that are
``class_excluded`` or review-dismissed are not objects to label and are
never counted.
"""

from __future__ import annotations

import asyncio
import hashlib
import random
import re
import uuid
from dataclasses import dataclass, field, replace
from itertools import batched
from typing import TYPE_CHECKING, Any, Literal

from src.clients.s3_client import ObjectStoreError
from src.clients.storage.scratch import remove_inside
from src.config.storage import scratch_root
from src.core.logging import get_logger
from src.services.curation.export_readiness import NothingToExportError
from src.services.curation.export_support import (
    ImageJob,
    copy_image_jobs,
    even_stratified_sample,
    export_store,
    is_stored_original,
)
from src.services.near_duplicates.collapse import collapse_near_duplicates as collapse_rows
from src.utils.task_group import run_all


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

    from src.services.curation.export_support import _ExportRow


logger = get_logger(__name__)

_SAFE_STEM = re.compile(r'[^A-Za-z0-9._-]')
# Stored originals of a bucket that are on the scratch disk at once for a byte copy.
FETCH_BATCH = 200
ORIGINALS_DIR = 'export-originals'


@dataclass
class _ExportImage:
    """One source image and every validated object the export writes for it.

    ``image_id`` + ``has_test_crop`` make it a ``CollapsibleRow``,
    so near-duplicate collapse runs on images directly. ``has_test_crop``
    is true when any object on the image is a frozen ``test_holdout``
    item; the whole image then goes to ``test``.
    """

    image_id: str
    image_path: str
    objects: list[_ExportRow] = field(default_factory=list)
    has_test_crop: bool = False


def group_rows_by_image(rows: Iterable[_ExportRow]) -> list[_ExportImage]:
    """Group object rows by ``image_id``, sorted by ``image_id``.

    Objects inside an image are sorted by ``item_id`` so the written label
    file is byte-identical across re-runs regardless of scroll order.
    """
    images: dict[str, _ExportImage] = {}
    for row in rows:
        image = images.get(row.image_id)
        if image is None:
            image = images[row.image_id] = _ExportImage(row.image_id, row.image_path)
        image.objects.append(row)
        image.has_test_crop = image.has_test_crop or row.has_test_crop
    for image in images.values():
        image.objects.sort(key=lambda r: r.item_id)
    return [images[k] for k in sorted(images)]


def normalized_box(bbox: Any) -> tuple[float, float, float, float] | None:
    """A stored ``bbox_norm`` as a clamped ``(x1, y1, x2, y2)``, or ``None``.

    ``bbox_norm`` is normalized to the full source frame (``[0, 1]`` on
    both axes). Corners are clamped to the frame before the box is
    judged, so a slightly out-of-frame box is kept at its visible extent
    and a box with no area inside the frame is rejected.
    """
    if not isinstance(bbox, list | tuple) or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = (min(max(float(v), 0.0), 1.0) for v in bbox)
    except (TypeError, ValueError):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def yolo_line(export_class_id: int, bbox: Sequence[float]) -> str:
    """One YOLO label line, ``cls cx cy w h``, relative to the full source image."""
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    return f'{export_class_id} {cx:.6f} {cy:.6f} {x2 - x1:.6f} {y2 - y1:.6f}'


def image_file_stem(image_id: str) -> str:
    """Filesystem-safe stem for an image's label and image files.

    Ingest ids are hex digests, which pass through unchanged. Anything
    else has unsafe characters replaced, plus a short digest of the raw id
    so two ids that differ only in replaced characters can't collide.
    """
    safe = _SAFE_STEM.sub('_', image_id)
    if safe == image_id and image_id not in ('', '.', '..'):
        return image_id
    return f'{safe}-{hashlib.sha256(image_id.encode()).hexdigest()[:12]}'


def rarest_class_key(image: _ExportImage, class_frequency: dict[int, int]) -> str:
    """The stratum an image counts toward when a ``max_images`` cap samples.

    The image's rarest class across the pool (ties to the lowest dense id),
    so an image carrying a rare class is sampled as that class and a
    common class sharing the frame can't crowd it out.
    """
    rarest = min(
        {o.export_class_id for o in image.objects},
        key=lambda cid: (class_frequency.get(cid, 0), cid),
    )
    return str(rarest)


def unlabeled_items_by_image(
    rows: Iterable[_ExportRow], photo_items: dict[str, int]
) -> dict[str, int]:
    """``{image_id: n}`` for the images with at least one unlabeled object.

    ``photo_items`` is each image's count of non-excluded, non-dismissed items, read in the
    manifest's snapshot; the objects the export writes (``rows``) are subtracted from it.
    """
    written: dict[str, int] = {}
    for row in rows:
        written[row.image_id] = written.get(row.image_id, 0) + 1
    counts = {image_id: n - written.get(image_id, 0) for image_id, n in photo_items.items()}
    return {image_id: n for image_id, n in counts.items() if n > 0 and image_id in written}


async def copy_export_images(
    jobs: Sequence[ImageJob],
    *,
    resize_mode: Literal['aspect'] | None,
    image_size: int,
    max_workers: int,
    strip_gps: bool = False,
) -> dict[str, Any]:
    """Copy every image of ``jobs`` (``aspect`` resizes the long side down to ``image_size``, as
    the engine's derived whole-frame cut) and return the ``image_copy`` manifest block.
    ``strip_gps`` removes the GPS tags from byte copies (the project's ``drop`` location policy)."""
    return await copy_image_jobs_from_store(
        jobs,
        max_side=image_size if resize_mode == 'aspect' else 0,
        max_workers=max_workers,
        strip_gps=strip_gps,
    )


async def copy_image_jobs_from_store(
    jobs: Sequence[ImageJob], *, max_side: int, max_workers: int, strip_gps: bool = False
) -> dict[str, Any]:
    """:func:`copy_image_jobs` for sources that may be stored originals of a bucket (``store/...``).

    A cut or a resize is the engine's, which reads the bucket itself. A byte copy needs the file:
    those originals are downloaded ``FETCH_BATCH`` at a time into a folder under the scratch root,
    copied (or stripped of GPS) into the export tree, and the folder is removed before the next
    batch. A local source folder, and every source of a local store, is read in place as always.
    """
    stored = [job for job in jobs if is_stored_original(job.src)]
    engine = [job for job in stored if job.box is not None or max_side > 0]
    plain = [job for job in stored if job.box is None and max_side == 0]
    in_place = [job for job in jobs if not is_stored_original(job.src)]
    blocks = [
        await copy_image_jobs(
            [*in_place, *engine], max_side=max_side, max_workers=max_workers, strip_gps=strip_gps
        )
    ]
    # One batch at a time: the scratch disk holds at most FETCH_BATCH originals.
    blocks.extend(
        [
            await _copy_fetched_batch(batch, max_workers=max_workers, strip_gps=strip_gps)
            for batch in batched(plain, FETCH_BATCH)
        ]
    )
    return {
        'attempted': sum(b['attempted'] for b in blocks),
        'copied': sum(b['copied'] for b in blocks),
        'failed': sum(b['failed'] for b in blocks),
        'errors': [error for b in blocks for error in b['errors']][:20],
    }


async def _copy_fetched_batch(
    batch: Sequence[ImageJob], *, max_workers: int, strip_gps: bool
) -> dict[str, Any]:
    """Download ``batch`` into its own scratch folder, copy it, remove the folder (always)."""
    folder = scratch_root() / ORIGINALS_DIR / uuid.uuid4().hex
    try:
        fetched = await _fetch_all(batch, folder, max_workers)
        stats = await copy_image_jobs(
            [job for job in fetched if isinstance(job, ImageJob)],
            max_side=0,
            max_workers=max_workers,
            strip_gps=strip_gps,
        )
    finally:
        remove_inside(folder)
    errors = [error for error in fetched if isinstance(error, str)]
    return {
        'attempted': stats['attempted'] + len(errors),
        'copied': stats['copied'],
        'failed': stats['failed'] + len(errors),
        'errors': [*errors, *stats['errors']],
    }


async def _fetch_all(
    batch: Sequence[ImageJob], folder: Path, max_workers: int
) -> list[ImageJob | str]:
    """Each job of ``batch`` as the job on its downloaded file, or the error text of its download."""
    store = export_store()
    gate = asyncio.Semaphore(max_workers)

    async def fetch_one(position: int, job: ImageJob) -> ImageJob | str:
        local = folder / str(position)
        async with gate:
            try:
                await asyncio.to_thread(store.fetch, job.src, local)
            except (OSError, ObjectStoreError) as exc:
                return f'{job.src}: {exc}'
        return replace(job, src=str(local))

    return await run_all([fetch_one(i, job) for i, job in enumerate(batch)])


async def select_export_images(
    rows: list[_ExportRow],
    photo_items: dict[str, int],
    *,
    require_fully_labeled_images: bool,
    collapse_near_duplicates: bool,
    max_images: int | None,
    seed: int,
) -> tuple[list[_ExportImage], dict[str, int], dict[str, Any]]:
    """Group dense-id rows into images, then apply the partial-frame
    policy, the near-dup collapse and the ``max_images`` cap, in that
    order -- so a dropped partial frame can't knock out a fully labeled
    near-duplicate, and the cap lands on exactly ``min(max_images, pool)``
    images.

    Returns ``(images, unlabeled_by_image, info)``.
    """
    images = group_rows_by_image(rows)
    unlabeled = unlabeled_items_by_image(rows, photo_items)
    dropped_partial = 0
    if require_fully_labeled_images:
        full = [im for im in images if not unlabeled.get(im.image_id)]
        dropped_partial = len(images) - len(full)
        if not full:
            raise NothingToExportError(
                f'require_fully_labeled_images: all {len(images)} image(s) with a validated '
                'object also carry an unreviewed or unexported object; none is fully labelled'
            )
        images = full
    dedup_stats: dict[str, Any] = {'enabled': False}
    if collapse_near_duplicates:
        kept, dedup_stats = await collapse_rows(images)
        images = sorted(kept, key=lambda im: im.image_id)

    sampling_mode = 'all'
    if max_images is not None and len(images) > max_images:
        frequency: dict[int, int] = {}
        for image in images:
            for obj in image.objects:
                frequency[obj.export_class_id] = frequency.get(obj.export_class_id, 0) + 1
        images = even_stratified_sample(
            images, max_images, lambda im: rarest_class_key(im, frequency), random.Random(seed)
        )
        images.sort(key=lambda im: im.image_id)
        sampling_mode = 'stratified_even'
        logger.info('export_sampled', n_images=len(images), max_images=max_images)
    info = {
        'dedup': dedup_stats,
        'sampling_mode': sampling_mode,
        'images_dropped_not_fully_labeled': dropped_partial,
    }
    return images, unlabeled, info


__all__ = [
    'copy_export_images',
    'group_rows_by_image',
    'image_file_stem',
    'normalized_box',
    'rarest_class_key',
    'select_export_images',
    'unlabeled_items_by_image',
    'yolo_line',
]
