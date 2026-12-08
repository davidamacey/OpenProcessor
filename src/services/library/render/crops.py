"""The picture file of every shot of a render, and of every slot of a print: the engine cuts it, Python only names it.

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

:func:`cut_files` is the general call: a want is a photo, a box and the long side to ask for. A render's
:func:`shot_files` is one size for every shot; a print export asks each slot at its own ladder size and, with
``track_new``, is told which cut files did not exist before (it forgets exactly those afterwards).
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
    missing_crop_cuts,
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


@dataclass(frozen=True)
class CutWant:
    """The photo, the box and the long side of the file a caller needs."""

    photo: DerivedPhoto
    box: Rect
    max_side: int


@dataclass(frozen=True)
class NewCut:
    """A crop file that did not exist when :func:`cut_files` looked: the photo's wire id and the file name."""

    image_id: str
    name: str


@dataclass(frozen=True)
class CutFiles:
    """The local file of each want in the order of the wants, and (with ``track_new``) the files the call made."""

    files: list[Path]
    new: list[NewCut]


async def cut_files(
    wants: Sequence[CutWant], fetch: CropFetch | None = None, *, track_new: bool = False
) -> CutFiles:
    """The local file of each want, in the order of ``wants``: the folder store's file, or with ``fetch``
    (the store is a bucket) a copy fetched into the caller's scratch folder. One engine call per photo.

    With ``track_new`` the cuts whose file was not in the store are read before the engine runs
    (:func:`missing_crop_cuts`) and returned in ``new``; a cut another writer makes between that read and
    the engine call is reported too, which only makes the caller forget a cache entry it may cut again.

    Raises:
        DerivedBusyError: the engine stayed busy for every try.
        DerivedRenderError: the engine answered and the file is not there.
        FileNotFoundError: the photo's original is gone.
    """
    by_photo: dict[str, list[int]] = {}
    for position, want in enumerate(wants):
        by_photo.setdefault(want.photo.image_id, []).append(position)
    found: dict[int, str] = {}
    new: dict[tuple[str, str], NewCut] = {}
    for positions in by_photo.values():
        photo = wants[positions[0]].photo
        cuts = [CropCut(wants[p].box, max_side=wants[p].max_side) for p in positions]
        if track_new:
            for cut in await missing_crop_cuts(photo, cuts):
                new.setdefault((photo.image_id, cut.name), NewCut(photo.image_id, cut.name))
        keys = await _keys(photo, cuts)
        found.update(zip(positions, keys, strict=True))
    keys = [found[position] for position in range(len(wants))]
    if fetch is not None:
        files = await asyncio.to_thread(_fetch_all, fetch, keys)
    else:
        files = [served_file(key) for key in keys]
    return CutFiles(files, list(new.values()))


async def shot_files(
    wants: Sequence[ShotWant], preset: Preset, fetch: CropFetch | None = None
) -> list[Path]:
    """The local file of each shot, in the order of ``wants``, cut at :func:`crop_max_side` of ``preset``.

    Raises:
        DerivedBusyError: the engine stayed busy for every try.
        DerivedRenderError: the engine answered and the file is not there.
        FileNotFoundError: the photo's original is gone.
    """
    side = crop_max_side(preset)
    return (await cut_files([CutWant(w.photo, w.box, side) for w in wants], fetch)).files
