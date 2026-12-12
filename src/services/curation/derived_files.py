"""Derived files for readers: the store key of a crop or a thumbnail, made on a miss.

The engine writes every derived file (``INTERFACE.md`` section 7); Python only names it. Each
``*_store_key`` function computes the key (:mod:`src.domain.derived_keys`), checks the file in the
store and, when it is not there, has the engine write it once (the plan with no branch and a
``derived`` input holding just that cut or thumbnail). They return keys, never a path or bytes:
a route answers :func:`derived_stored_file` and the front sends the object, :func:`served_file` turns
a key into a local path for a job that feeds a tool, and :func:`derived_bytes` reads the file for a
caller that sends the picture on.
"""

from __future__ import annotations

import asyncio
import dataclasses
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.clients import photo_path, photo_path_errors, photo_path_keys
from src.clients.storage.roots import build_rooted_store
from src.config.project_context import current_project_key
from src.config.storage import storage_root_paths
from src.core.exceptions import EngineUnavailableError
from src.domain import (
    derived_keys,
    frame_engine_outputs as engine_out,
    frame_engine_wire as wire,
    preview_geometry,
)
from src.domain.content_ref import ContentRef, PhotoFile
from src.domain.storage_keys import STORE_ROOT, crop_key, make_key, parse_key
from src.domain.stored_file import StoredFile
from src.services.curation.ingest_gpu_decode import (
    CALL_FAILED,
    DERIVED_FAILED,
    OVERLOADED,
    EngineFailure,
    call_engine,
)


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping, Sequence
    from pathlib import Path

    from src.clients.model_pool import AsyncModelPool

#: The engine refuses a ``derived`` input with more cuts than this (``INTERFACE.md`` section 9):
#: a photo with more missing cuts is sent in several calls.
MAX_CUTS_PER_CALL = 512
#: The engine plan of a render on a miss: no branch, only the ``derived`` work.
_NO_BRANCH_PLAN = wire.EnginePlan(branches=())
WHOLE_FRAME = (0.0, 0.0, 1.0, 1.0)
#: What a client is told to wait when the engine could not take the render (seconds).
RETRY_AFTER_SECONDS = 5
#: The engine's ``status`` for an original that is gone, or whose size or hash no longer matches.
_SOURCE_MISSING = 'missing'
_SOURCE_CHANGED = 'changed'
_BUSY_REASONS = frozenset({OVERLOADED, CALL_FAILED, DERIVED_FAILED})
#: The front's answers that say there is no file to read for the key: the file is gone, not readable, outside every
#: root the front reads, or (a key of a kind the front does not read) not one it can name. A render has no source
#: then, which a route answers as the typed ``source_missing`` 404, never as a failed render.
_UNREADABLE_KINDS = frozenset({'not_found', 'not_readable', 'bad_key', 'not_allowed'})


class DerivedBusyError(EngineUnavailableError):
    """The engine or the front could not take the render now (busy, restarting, or it failed to
    write the store): the route answers 503 with ``Retry-After``, a retry can succeed.
    ``engine_down`` is set when the engine could not be reached at all (it is not running), not
    when it answered that it is full."""

    def __init__(
        self, message: str, retry_after: int = RETRY_AFTER_SECONDS, *, engine_down: bool = False
    ) -> None:
        self.retry_after = retry_after
        self.engine_down = engine_down
        super().__init__(message)


class DerivedRenderError(RuntimeError):
    """The engine answered but the file is not there: the photo cannot be rendered."""


class DerivedSourceChangedError(DerivedRenderError):
    """The original on disk is no longer the file that was ingested (its size or hash moved): the
    route answers a typed 409, the source needs a re-scan."""


@dataclass(frozen=True)
class DerivedPhoto:
    """A stored photo: its wire id and its name, the absolute path, or the key where no path is at
    hand (an object of a bucket store has none; the region worker names a photo by its key).

    A photo read from ``photos`` also carries its ``storage_key`` and, when the row has them, its
    ``content`` (size, imohash, sha256), so a render needs no fingerprint from the front."""

    image_id: str
    image_path: str
    storage_key: str | None = None
    content: ContentRef | None = None
    media_kind: str = 'photo'
    """``video`` for a registered video: the engine cuts its files from the poster, never from the video."""
    locked: bool = False
    """The photo is in the locked folder: every answer that carries its bytes is ``no-store``."""
    cache_key: str | None = None
    """The content cache key of a photo read from ``photos`` (``c=`` of its urls); what a ``no-cache`` answer's
    ETag names, since the id and the path stay when the file is edited in place."""


@dataclass(frozen=True)
class CropCut:
    """One crop of a photo: a normalised box and the three numbers of its variant."""

    box: tuple[float, float, float, float]
    pad: float = 0.0
    min_side: int = 0
    max_side: int = 0

    @property
    def name(self) -> str:
        return derived_keys.crop_name(self.box, self.pad, self.min_side, self.max_side)

    def spec(self) -> wire.CutSpec:
        return wire.CutSpec(self.box, self.pad, self.min_side, self.max_side)


def _exists_all(keys: Sequence[str]) -> list[bool]:
    store = build_rooted_store(storage_root_paths())
    return [store.exists(key) for key in keys]


async def _missing(keys: Sequence[str]) -> list[int]:
    """The positions of ``keys`` that are not in the store."""
    present = await asyncio.to_thread(_exists_all, keys)
    return [i for i, here in enumerate(present) if not here]


def _rendition_key(photo: DerivedPhoto, name: str) -> str:
    return make_key(
        STORE_ROOT,
        *derived_keys.derived_dir(current_project_key()).split('/'),
        derived_keys.THUMBS,
        derived_keys.check_image_id(photo.image_id),
        derived_keys.rendition_file_name(name),
    )


async def _poster_file(photo: DerivedPhoto) -> PhotoFile:
    """The source of a video row's files: its largest stored rendition (the poster the analysis wrote).
    The photo engine decodes pictures, so the video file is never handed to it; when no rendition is left
    there is no source (``FileNotFoundError``, the typed source-missing answer) until the video is analysed
    again.

    Raises:
        FileNotFoundError: no rendition of the video is in the store.
    """
    keys = [_rendition_key(photo, entry.name) for entry in reversed(derived_keys.RENDITIONS)]
    absent = set(await _missing(keys))
    for position, key in enumerate(keys):
        if position not in absent:
            return await _fingerprinted(photo, key)
    raise FileNotFoundError(photo.image_path)


def _read_failure(photo: DerivedPhoto, answer: photo_path_errors.PhotoPathError) -> Exception:
    """What a front answer that is an error means for the render of ``photo``."""
    if answer.kind in _UNREADABLE_KINDS:
        return FileNotFoundError(photo.image_path)
    return DerivedRenderError(f'the photo {photo.image_id} cannot be read: {answer.kind}')


def _source_key(photo: DerivedPhoto) -> str:
    try:
        return photo.storage_key or photo_path_keys.file_key(photo.image_path)
    except photo_path_keys.UnservablePathError as exc:
        raise FileNotFoundError(photo.image_path) from exc


async def _fingerprints(keys: Sequence[str]) -> list[ContentRef | photo_path_errors.PhotoPathError]:
    try:
        return await photo_path.get_photo_path_client().fingerprint(keys)
    except photo_path_errors.PhotoPathUnavailableError as exc:
        raise DerivedBusyError(f'the photo front is unavailable: {exc}') from exc


async def _fingerprinted(photo: DerivedPhoto, key: str) -> PhotoFile:
    [answer] = await _fingerprints([key])
    if isinstance(answer, photo_path_errors.PhotoPathError):
        raise _read_failure(photo, answer)
    return PhotoFile(key, answer)


async def _source_file(photo: DerivedPhoto) -> PhotoFile:
    """The photo as the engine reads it: its key and its content, from the stored row when it has
    them, else as the front reports it. A video row is read through its poster (:func:`_poster_file`)."""
    if photo.media_kind == 'video':
        return await _poster_file(photo)
    key = _source_key(photo)
    if photo.content is not None:
        return PhotoFile(key, photo.content)
    return await _fingerprinted(photo, key)


async def photos_with_content(photos: Sequence[DerivedPhoto]) -> list[DerivedPhoto | Exception]:
    """``photos`` each carrying its content, in order: the front is asked once for every photo that has
    none, where :func:`_source_file` would ask once per photo. A photo whose file the front cannot read
    comes back as the error its render would raise (``FileNotFoundError``, :class:`DerivedRenderError`).
    A video row is returned as it is: it is read through its poster.

    Raises:
        DerivedBusyError: the photo front is unavailable.
    """
    out: list[DerivedPhoto | Exception] = list(photos)
    asked: list[tuple[int, str]] = []
    for position, photo in enumerate(photos):
        if photo.content is not None or photo.media_kind == 'video':
            continue
        try:
            asked.append((position, _source_key(photo)))
        except FileNotFoundError as exc:
            out[position] = exc
    answers = await _fingerprints([key for _, key in asked]) if asked else []
    for (position, _), answer in zip(asked, answers, strict=True):
        out[position] = (
            _read_failure(photos[position], answer)
            if isinstance(answer, photo_path_errors.PhotoPathError)
            else dataclasses.replace(photos[position], content=answer)
        )
    return out


@asynccontextmanager
async def _engine_pool() -> AsyncIterator[AsyncModelPool]:
    """The pool a render calls the engine on: the API's, opened by its lifespan; in a Celery job
    (no lifespan) one opened for this render and closed after it. Each job runs in an event loop
    of its own and a gRPC aio channel belongs to the loop that made it, so a pool opened once per
    worker process would be unusable in the next job's loop. Channels connect on first use, so
    one channel and one call in flight cost nothing at open."""
    from src.app.resources import AppResources
    from src.clients.frame_engine import open_pool

    if AppResources.frame_engine_pool is not None:
        yield AppResources.frame_engine_pool
        return
    pool = await open_pool(pool_size=1, max_concurrent=1)
    try:
        yield pool
    finally:
        await pool.close()


async def _render(
    photo: DerivedPhoto, *, cuts: Sequence[CropCut] = (), renditions: Sequence[str] = ()
) -> None:
    """Ask the engine, once, to write ``cuts`` and ``renditions`` of ``photo``."""
    source = await _source_file(photo)
    spec = wire.DerivedSpec(
        project_key=current_project_key(),
        image_id=photo.image_id,
        cuts=tuple(c.spec() for c in cuts),
        renditions=tuple(renditions),
    )
    async with _engine_pool() as pool:
        answer = await call_engine(
            pool, source, _NO_BRANCH_PLAN, caller='derived_files', derived=spec
        )
    if isinstance(answer, EngineFailure):
        if answer.reason == _SOURCE_MISSING:
            raise FileNotFoundError(photo.image_path)
        if answer.reason == _SOURCE_CHANGED:
            raise DerivedSourceChangedError(
                f'the original of {photo.image_id} changed after it was ingested'
            )
        message = f'the engine did not write the derived files of {photo.image_id}: {answer.reason}'
        if answer.reason in _BUSY_REASONS:
            raise DerivedBusyError(message, engine_down=answer.reason == CALL_FAILED)
        raise DerivedRenderError(message)
    written = {bytes(n).decode() for n in answer.outputs.get(engine_out.DERIVED_NAMES, [])}
    wanted = {c.name for c in cuts} | {derived_keys.rendition_file_name(r) for r in renditions}
    if not wanted <= written:
        raise DerivedRenderError(
            f'the engine did not write {sorted(wanted - written)} for {photo.image_id}'
        )


def _crop_key(photo: DerivedPhoto, cut: CropCut) -> str:
    return crop_key(current_project_key(), photo.image_id, cut.name)


async def missing_cuts(
    items: Sequence[tuple[DerivedPhoto, Sequence[CropCut]]],
) -> list[list[CropCut]]:
    """For each ``(photo, cuts)``, the cuts whose file is not in the store, in the order of ``cuts``:
    one read of the store for every cut of every photo, so a job that walks many photos finds the
    ones that need the engine without a read each."""
    absent = set(await _missing([_crop_key(p, c) for p, cuts in items for c in cuts]))
    out: list[list[CropCut]] = []
    position = 0
    for _, cuts in items:
        out.append([cut for i, cut in enumerate(cuts, start=position) if i in absent])
        position += len(cuts)
    return out


async def missing_crop_cuts(photo: DerivedPhoto, cuts: Sequence[CropCut]) -> list[CropCut]:
    """The ``cuts`` of ``photo`` whose file is not in the store, in the order of ``cuts``.

    The check :func:`crop_store_keys` makes before it asks the engine; a caller that must know which
    files a call wrote (a job that forgets them afterwards) reads it first. Blocking store reads run in
    a worker thread.
    """
    [missing] = await missing_cuts([(photo, cuts)])
    return missing


async def crop_store_keys(photo: DerivedPhoto, cuts: Sequence[CropCut]) -> list[str]:
    """The store keys of ``cuts`` of one photo, in the order of ``cuts``.

    The files that are missing are written by the engine in as few calls as the bound allows
    (one for up to 512 cuts: the engine decodes the original once per call). A worker that needs
    several crops of one photo calls this, never :func:`crop_store_key` in a loop.

    Raises:
        ValueError: ``photo`` is a video and a cut is not the whole frame: a video is read through its poster,
            which is one frame, so a box of another frame would cut the wrong pixels (cut a video's face from
            its kept still instead, :func:`src.services.library.people.faces.face_source`).
    """
    if photo.media_kind == 'video' and any(cut.box != WHOLE_FRAME for cut in cuts):
        raise ValueError(f'a box of a video is not cut from its poster: {photo.image_id}')
    keys = [_crop_key(photo, cut) for cut in cuts]
    unique: dict[str, CropCut] = {}
    for cut in await missing_crop_cuts(photo, cuts):
        unique.setdefault(cut.name, cut)
    todo = list(unique.values())
    for start in range(0, len(todo), MAX_CUTS_PER_CALL):
        await _render(photo, cuts=todo[start : start + MAX_CUTS_PER_CALL])
    return keys


async def crop_store_key(
    photo: DerivedPhoto,
    box: Sequence[float],
    pad: float = 0.0,
    min_side: int = 0,
    max_side: int = 0,
) -> str:
    """The store key of one crop of ``photo`` (``ValueError`` for a box or bounds the key rule
    refuses); the engine writes it when it is missing."""
    cut = CropCut(
        (float(box[0]), float(box[1]), float(box[2]), float(box[3])), pad, min_side, max_side
    )
    [key] = await crop_store_keys(photo, [cut])
    return key


async def crop_thumbnail_store_key(
    photo: DerivedPhoto,
    box: Sequence[float],
    size: int | None,
    photo_size: tuple[int, int] | None,
) -> str:
    """The store key of the crop a grid shows at ``size``.

    A variant with ``max_side`` of ``size``, written once on a miss, so a grid never downloads a
    source-size crop. The plain crop when ``size`` is absent or the crop is no larger than it (the
    variant would hold the same pixels): the file ingest wrote, no engine call. ``photo_size`` is
    the stored ``(width, height)``; without it the variant is asked for.
    """
    if size is not None and (
        photo_size is None or preview_geometry.long_side(box, *photo_size) > size
    ):
        return await crop_store_key(photo, box, max_side=size)
    return await crop_store_key(photo, box)


def rendition_for(size: int) -> derived_keys.Rendition:
    """The smallest thumbnail whose long side is at least ``size``, else the largest."""
    for entry in derived_keys.RENDITIONS:
        if entry.long_side >= size:
            return entry
    return derived_keys.RENDITIONS[-1]


async def rendition_store_key(photo: DerivedPhoto, size: int) -> str:
    """The store key of the thumbnail of ``photo`` that serves ``size`` (see :func:`rendition_for`);
    the engine writes it when it is missing."""
    entry = rendition_for(size)
    key = _rendition_key(photo, entry.name)
    if await _missing([key]):
        await _render(photo, renditions=[entry.name])
    return key


#: The long sides a whole-frame file above the largest thumbnail is served at: a request is
#: rounded up to the next one, so a client cannot store one more file per distinct ``max_dim``.
_WHOLE_FRAME_SIDES = (2048, 4096, derived_keys.MAX_CUT_MAX_SIDE)


def whole_frame_side(max_dim: int) -> int:
    """The long side a whole-frame request of ``max_dim`` above the largest thumbnail is served at:
    the next of :data:`_WHOLE_FRAME_SIDES`, the engine's bound for anything beyond them."""
    return next((side for side in _WHOLE_FRAME_SIDES if max_dim <= side), _WHOLE_FRAME_SIDES[-1])


async def whole_frame_store_key(photo: DerivedPhoto, max_dim: int) -> str:
    """The store key of the whole photo with its long side at most ``max_dim``.

    Up to the largest thumbnail that is :func:`rendition_store_key`; above it a whole-frame crop
    variant (box ``[0, 0, 1, 1]``, no padding, ``max_side`` :func:`whole_frame_side` of ``max_dim``),
    written once on a miss. A photo smaller than that is served at its own size.
    """
    largest = derived_keys.RENDITIONS[-1]
    if max_dim <= largest.long_side:
        return await rendition_store_key(photo, max_dim)
    return await crop_store_key(photo, WHOLE_FRAME, max_side=whole_frame_side(max_dim))


def derived_bytes(key: str) -> bytes:
    """The bytes of a derived file in the store (blocking: callers off the loop use a thread)."""
    _check_derived_key(key)
    with build_rooted_store(storage_root_paths()).open_read(key) as handle:
        return handle.read()


def derived_stored_file(
    key: str, headers: Mapping[str, str], media_type: str = 'image/jpeg'
) -> StoredFile:
    """The derived file ``key`` names, as a route answers it (``store_response`` names it to the front,
    which sends the object from a folder or a bucket).

    Raises:
        ValueError: ``key`` is not a derived file key.
    """
    _check_derived_key(key)
    return StoredFile(key, media_type, headers)


def served_file(key: str) -> Path:
    """The file of a derived key on the local store, for a job that hands it to a tool (a slideshow
    render). The only caller of ``local_path`` for a derived file; a route answers
    :func:`derived_stored_file`."""
    _check_derived_key(key)
    return build_rooted_store(storage_root_paths()).local_path(key)


def _check_derived_key(key: str) -> None:
    parsed = parse_key(key)
    if (
        parsed.root != STORE_ROOT
        or parsed.parts[:1] != ('projects',)
        or parsed.parts[2:3] != ('derived',)
    ):
        raise ValueError(f'not a derived file key: {key!r}')


__all__ = [
    'MAX_CUTS_PER_CALL',
    'WHOLE_FRAME',
    'CropCut',
    'DerivedBusyError',
    'DerivedPhoto',
    'DerivedRenderError',
    'DerivedSourceChangedError',
    'crop_store_key',
    'crop_store_keys',
    'crop_thumbnail_store_key',
    'derived_bytes',
    'derived_stored_file',
    'missing_cuts',
    'photos_with_content',
    'rendition_for',
    'rendition_store_key',
    'served_file',
    'whole_frame_store_key',
]
