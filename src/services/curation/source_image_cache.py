"""Source-image page-cache hints, plus the tmpfs item-crop cache.

Two independent things share this module because both sit between the
ingest path and a downstream reader of the same bytes:

* :func:`prefetch_paths` / :func:`release_after_decode` — generic,
  dataset-agnostic wrappers around :func:`os.posix_fadvise` that let
  callers hint the kernel page cache for *source* images on NAS/NVM
  storage.
* :func:`write_crop_cache` — the write side of the tmpfs item-crop
  cache (``CurationConfig.crop_cache_dir``). The curation ingest
  service writes each item's JPEG bytes here at ingest time; downstream
  readers (the detection worker, the VLM router) read
  ``<crop_cache_dir>/<slug>/<crop_id>.jpg`` (:func:`crop_cache_file`)
  before falling back to re-cropping from the source image. Crop ids are
  content-derived, so two projects can hold the same id; the per-project
  directory keeps their files apart and lets a project delete remove
  exactly its own. Before this, the cache had readers and no
  writer (100% miss rate out of the box).

``prefetch_paths`` / ``release_after_decode`` tolerate missing files
(logged at DEBUG, skipped) and are safe to call from any thread.
``write_crop_cache`` is best-effort: a write failure is logged and
swallowed, never raised, since a cache miss just costs a downstream
re-crop rather than losing data.
"""

from __future__ import annotations

import contextlib
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

from src.config.project_context import current_project
from src.services.detection.crop_sizing import cap_crop
from src.utils.stage_timing import add_stage_bytes, stage_timer


if TYPE_CHECKING:
    from PIL import Image


logger = logging.getLogger(__name__)

DEFAULT_CROP_CACHE_QUALITY = 90


def project_crop_cache_dir(cache_root: str | Path | None) -> Path | None:
    """The bound project's directory under ``cache_root`` (``<root>/<slug>``), or ``None``
    when the cache is disabled. Resolve it where the project is bound and hand it to
    :func:`write_crop_cache`, which may run on a thread that carries no binding."""
    if not cache_root:
        return None
    return Path(cache_root) / current_project().record.slug


def crop_cache_file(cache_root: str | Path, crop_id: str) -> Path:
    """The bound project's cache file for ``crop_id``."""
    return Path(cache_root) / current_project().record.slug / f'{crop_id}.jpg'


def evict_crop_cache(cache_root: str | Path | None, crop_id: str) -> None:
    """Delete the bound project's cached picture of ``crop_id``; a missing file is the goal."""
    if not cache_root:
        return
    with contextlib.suppress(OSError):
        crop_cache_file(cache_root, crop_id).unlink()


def write_crop_cache(
    crop_id: str,
    crop: Image.Image | bytes,
    cache_dir: str | Path,
    *,
    quality: int = DEFAULT_CROP_CACHE_QUALITY,
    max_side: int = 0,
) -> None:
    """Write one item crop's JPEG bytes to the tmpfs crop cache.

    Best-effort: a write failure is logged and swallowed, not raised —
    a downstream reader falls back to re-cropping from the source image
    on a miss, so a cache-write failure never blocks ingest.

    Args:
        crop_id: The item's stable id; the cache key is ``<crop_id>.jpg``.
        crop: A decoded PIL crop, already in the desired orientation, or that crop already
            encoded as JPEG (the GPU decode's), written as is.
        cache_dir: The project's cache directory (:func:`project_crop_cache_dir`).
            A falsy value disables the cache entirely (no-op).
        quality: JPEG encode quality.
        max_side: Long-side cap for a decoded crop (0 = none); encoded bytes are written as is.
    """
    if not cache_dir:
        return
    try:
        cache_root = Path(cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        out = cache_root / f'{crop_id}.jpg'
        # Atomic write: tmp + rename so a partial write is never visible
        # to a concurrent reader.
        tmp = cache_root / f'{crop_id}.jpg.tmp.{os.getpid()}'
        if isinstance(crop, bytes):
            tmp.write_bytes(crop)
        else:
            with stage_timer('jpeg_encode'):
                cap_crop(crop, max_side).save(tmp, format='JPEG', quality=quality)
        tmp.replace(out)
        add_stage_bytes('jpeg_encode', out.stat().st_size)
    except (OSError, ValueError) as exc:
        logger.warning('write_crop_cache failed for crop_id=%s: %s', crop_id, exc)
