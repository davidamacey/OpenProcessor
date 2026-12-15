"""What the frame engine decodes for a photo: the photo, the JPEG a camera RAW carries, or the RAW in full.

A camera RAW that is a photo of its own (a lone RAW, no JPEG of the same name beside it) is decoded from the
full-size JPEG the camera stored inside it when that JPEG is large enough, and by the engine from the sensor data
(LibRaw, ``engine/crates/frame_engine/src/host/raw.rs``) when it is not (plan 08 section 4.7). The RAW stays the
photo's original: its key is what the row records and what is shown and downloaded. The picture is made once per
RAW content by the front's ``raw_preview`` call (:meth:`~src.clients.photo_path.PhotoPathClient.raw_preview`) and
kept at ``store/projects/<key>/derived/raw_previews/<sha256[0:2]>/<sha256>.jpg``
(:func:`~src.domain.storage_keys.raw_preview_key`); the same answer carries the size the RAW develops to.

:func:`decode_input` is the one place that decides, for every caller of the engine
(:func:`~src.services.curation.ingest_gpu_decode.call_engine` and :func:`~src.services.engine_inference.run`),
with the pure rule :func:`~src.domain.raw_formats.preview_serves`: the preview serves when its long side is at
least :data:`~src.domain.raw_formats.RAW_PREVIEW_MIN_LONG_SIDE`, its aspect matches the frame's, and every cut
the call asks for fits in its pixels. Otherwise the RAW file itself goes to the engine, with the reason, and the
decision is counted (``op_raw_decode_source_total``). A file counts as a RAW candidate by its name
(:func:`~src.domain.raw_formats.is_raw_candidate`) and the front decides by its content: a candidate that
ExifTool does not read as a camera RAW or a picture is refused (:class:`RawPreviewError`), never guessed. Two
kinds of candidate are decoded as they are: a file the front reads as a picture format the engine decodes (a
Raspberry Pi ``.raw`` or a phone's ``.dng`` that is a JPEG), and a TIFF (``.tif``, ``.tiff``) that is no RAW,
which the engine decodes itself like any other photo. Bytes a client sends carry no file for the front to read,
so they go as they are.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, TypeGuard

from src.clients import photo_path, photo_path_errors
from src.clients.storage.roots import build_rooted_store
from src.config.project_context import current_project_key
from src.config.storage import storage_root_paths
from src.core.logging import get_logger
from src.core.metrics import OP_RAW_DECODE_SOURCE_TOTAL
from src.domain.content_ref import PhotoFile
from src.domain.jpeg_markers import jpeg_size
from src.domain.raw_formats import (
    FULL_DECODE_REASONS,
    NO_EMBEDDED_JPEG,
    NOT_A_JPEG,
    PREVIEW_SERVED,
    TIFF_SUFFIXES,
    is_raw_candidate,
    preview_serves,
)


if TYPE_CHECKING:
    from src.domain.frame_engine_derived import DerivedSpec


logger = get_logger(__name__)

NOT_A_RAW = 'not_a_raw'
#: The front's answers that say the RAW has no usable picture inside: the RAW itself is decoded, not refused.
FULL_DECODE_KINDS = frozenset({NO_EMBEDDED_JPEG, NOT_A_JPEG})
#: The refusals of the front that name the file: a retry gives the same answer.
REFUSALS = frozenset({NOT_A_RAW})
#: The front could not answer now (busy, ExifTool down, store failing): a retry later can succeed.
UNAVAILABLE = 'unavailable'
#: The file is gone or unreadable.
UNREADABLE = 'unreadable'
_UNREADABLE_KINDS = frozenset({'not_found', 'not_readable', 'bad_key', 'not_allowed'})


class RawPreviewError(Exception):
    """A camera RAW gave no picture: ``kind`` is :data:`NOT_A_RAW`, :data:`UNAVAILABLE` or :data:`UNREADABLE`;
    ``detail`` names the file and says why."""

    def __init__(self, kind: str, detail: str) -> None:
        super().__init__(detail)
        self.kind = kind
        self.detail = detail


def _read(key: str) -> bytes | None:
    """The kept picture at ``key``, or ``None`` when it was not made yet (blocking)."""
    try:
        with build_rooted_store(storage_root_paths()).open_read(key) as handle:
            return handle.read()
    except FileNotFoundError:
        return None


def _error(photo: PhotoFile, answer: photo_path_errors.PhotoPathError) -> RawPreviewError:
    text = f'{photo.key}: {answer.detail}'
    if answer.kind in REFUSALS:
        return RawPreviewError(answer.kind, text)
    if answer.kind in _UNREADABLE_KINDS:
        return RawPreviewError(UNREADABLE, text)
    return RawPreviewError(UNAVAILABLE, text)


def is_raw_candidate_file(photo: bytes | PhotoFile) -> TypeGuard[PhotoFile]:
    """Whether ``photo`` is a file whose name may be a camera RAW's (bytes from a client never are)."""
    return isinstance(photo, PhotoFile) and is_raw_candidate(photo.key)


@dataclass(frozen=True)
class DecodeInput:
    """What the engine is given for one photo, and why."""

    photo: bytes | PhotoFile
    """The bytes the engine decodes (the preview's, or the client's own) or the file it reads by its key."""
    reason: str | None = None
    """``None`` for anything that is not a camera RAW's picture (the photo goes as it is);
    :data:`~src.domain.raw_formats.PREVIEW_SERVED` when ``photo`` is the JPEG inside the RAW; else one of
    :data:`~src.domain.raw_formats.FULL_DECODE_REASONS`: ``photo`` is the RAW and the engine decodes it in full."""
    preview_size: tuple[int, int] | None = None
    """The upright size of the embedded JPEG, when there was one the rule looked at."""
    full_size: tuple[int, int] | None = None
    """The upright size the RAW develops to, when the front could say."""

    @property
    def is_preview(self) -> bool:
        return self.reason == PREVIEW_SERVED

    @property
    def is_full_decode(self) -> bool:
        return self.reason in FULL_DECODE_REASONS


def count_decode_source(reason: str) -> None:
    """Count one RAW decision on ``op_raw_decode_source_total``: the preview when it served, else the RAW in full."""
    source = 'preview' if reason == PREVIEW_SERVED else 'full'
    OP_RAW_DECODE_SOURCE_TOTAL.labels(source=source, reason=reason).inc()


def full_decode(
    photo: PhotoFile,
    reason: str,
    preview_size: tuple[int, int] | None = None,
    full_size: tuple[int, int] | None = None,
) -> DecodeInput:
    """The RAW itself for the engine, for ``reason``; counted and logged once."""
    count_decode_source(reason)
    logger.info('raw_full_decode', reason=reason, key=photo.key)
    return DecodeInput(photo, reason, preview_size, full_size)


async def decode_input(photo: bytes | PhotoFile, derived: DerivedSpec | None = None) -> DecodeInput:
    """What to hand the engine for ``photo``: the picture inside a camera RAW as bytes when it serves, the RAW
    file when it does not, else ``photo`` itself (bytes the client sent, or a file the engine reads by its key).

    ``derived`` is the call's derived-file request: its ``cuts`` are what the preview must hold the pixels for.

    Raises:
        RawPreviewError: ``photo`` is a RAW candidate and the front refused it or could not answer (see ``kind``).
    """
    if not is_raw_candidate_file(photo):
        return DecodeInput(photo)
    project = current_project_key()
    try:
        [answer] = await photo_path.get_photo_path_client().raw_preview(project, [photo.key])
    except (
        photo_path_errors.PhotoPathUnavailableError,
        photo_path_errors.PhotoPathCallError,
    ) as exc:
        raise RawPreviewError(UNAVAILABLE, f'{photo.key}: the front did not answer: {exc}') from exc
    if isinstance(answer, photo_path_errors.PhotoPathError):
        if answer.kind == NOT_A_RAW and PurePosixPath(photo.key).suffix.lower() in TIFF_SUFFIXES:
            return DecodeInput(
                photo
            )  # a TIFF that is no RAW is a picture the engine decodes itself
        if answer.kind in FULL_DECODE_KINDS:
            return full_decode(photo, answer.kind)
        raise _error(photo, answer)
    if answer.key is None:
        return DecodeInput(
            photo
        )  # a JPEG, PNG, ... with a RAW name: the engine decodes it by its content
    kept = await asyncio.to_thread(_read, answer.key)
    if kept is None:
        msg = f'{photo.key}: the front kept no picture at {answer.key}'
        raise RawPreviewError(UNAVAILABLE, msg)
    try:
        preview = jpeg_size(kept)
    except ValueError:
        return full_decode(photo, NOT_A_JPEG, full_size=answer.full_size)
    if answer.full_size is None:
        # LibRaw cannot read this RAW, so there is no full decode to prefer: the preview is the only picture
        logger.info('raw_preview_without_full_size', key=photo.key)
        reason = None
    else:
        reason = preview_serves(preview, answer.full_size, () if derived is None else derived.cuts)
    if reason is not None:
        return full_decode(photo, reason, preview, answer.full_size)
    count_decode_source(PREVIEW_SERVED)
    return DecodeInput(kept, PREVIEW_SERVED, preview, answer.full_size)
