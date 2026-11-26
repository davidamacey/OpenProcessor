"""The picture file of every shot of a render: the engine cuts it, Python only names it.

Python decodes no photo (``tests/library/test_no_python_pixels.py``). For a shot the render asks
chapter 1's derived-file call (``src/services/curation/derived_files.py``) for the crop of the shot's
box at :func:`ffmpeg_graph.crop_max_side` (1.12 times the output's long side, so the deepest zoom
stays sharp); the engine writes the file on a miss, once, and a later render of the same box reads it.
A motion shot's box is the union of its two rectangles; a shot that is the whole photo on a blurred
fill takes the whole frame at the same side.

One engine call per photo (``crop_store_keys``): a photo that is in several shots has all its cuts
made together. A busy engine answers :class:`DerivedBusyError` with a retry hint; a bounded number of
tries waits for it (tenacity, https://tenacity.readthedocs.io/en/stable/) and then the error reaches
the job, which fails with a code the person can act on.

With the store on a bucket a crop file has no path: FFmpeg reads a copy fetched into a scratch folder the
render owns (``CropFetch``).
"""

from __future__ import annotations

import asyncio
import posixpath
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt, wait_fixed

from src.domain.memory_timeline import FULL_FRAME
from src.services.curation.derived_files import (
    RETRY_AFTER_SECONDS,
    CropCut,
    DerivedBusyError,
    DerivedPhoto,
    crop_store_keys,
    served_file,
)
from src.services.library.render.ffmpeg_graph import crop_max_side, needs_fill, shot_crop_box


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from src.clients.storage.roots import RootedStore
    from src.domain.memory_timeline import Preset, Rect

BUSY_ATTEMPTS: Final = 6
"""Tries at a busy engine, ``RETRY_AFTER_SECONDS`` apart: about 25 s in all."""


@dataclass(frozen=True)
class ShotWant:
    """The photo a shot shows and the box of the file it needs."""

    photo: DerivedPhoto
    box: Rect


def shot_box(shot_from: Rect, shot_to: Rect, photo_aspect: float, preset: Preset) -> Rect:
    """The box of a shot's file: the whole frame for a blurred fill, else the union of its rectangles."""
    if needs_fill(shot_from, shot_to, photo_aspect, preset):
        return FULL_FRAME
    return shot_crop_box(shot_from, shot_to)


async def _keys(photo: DerivedPhoto, cuts: Sequence[CropCut]) -> list[str]:
    async for attempt in AsyncRetrying(
        retry=retry_if_exception_type(DerivedBusyError),
        wait=wait_fixed(RETRY_AFTER_SECONDS),
        stop=stop_after_attempt(BUSY_ATTEMPTS),
        reraise=True,
    ):
        with attempt:
            return await crop_store_keys(photo, cuts)
    raise AssertionError('unreachable')  # pragma: no cover - AsyncRetrying always yields


@dataclass(frozen=True)
class CropFetch:
    """Where the crop files of a bucket store are copied for FFmpeg: ``folder`` is under the scratch root
    and belongs to the render, which removes it."""

    store: RootedStore
    folder: Path


def _fetch_all(fetch: CropFetch, keys: Sequence[str]) -> list[Path]:
    """One local copy per distinct key (a key used by two shots is downloaded once), in the order of ``keys``."""
    copies: dict[str, Path] = {}
    for key in dict.fromkeys(keys):
        copy = fetch.folder / f'{len(copies):04d}-{posixpath.basename(key)}'
        fetch.store.fetch(key, copy)
        copies[key] = copy
    return [copies[key] for key in keys]


async def shot_files(
    wants: Sequence[ShotWant], preset: Preset, fetch: CropFetch | None = None
) -> list[Path]:
    """The local file of each want, in the order of ``wants``: the folder store's file, or with ``fetch``
    (the store is a bucket) a copy fetched into the render's scratch folder.

    Raises:
        DerivedBusyError: the engine stayed busy for every try.
        DerivedRenderError: the engine answered and the file is not there.
        FileNotFoundError: the photo's original is gone.
    """
    side = crop_max_side(preset)
    by_photo: dict[str, list[int]] = {}
    for position, want in enumerate(wants):
        by_photo.setdefault(want.photo.image_id, []).append(position)
    found: dict[int, str] = {}
    for positions in by_photo.values():
        cuts = [CropCut(wants[p].box, max_side=side) for p in positions]
        keys = await _keys(wants[positions[0]].photo, cuts)
        found.update(zip(positions, keys, strict=True))
    keys = [found[position] for position in range(len(wants))]
    if fetch is not None:
        return await asyncio.to_thread(_fetch_all, fetch, keys)
    return [served_file(key) for key in keys]
