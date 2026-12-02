"""What the frame engine decodes for a photo: the photo, or for a camera RAW the JPEG it carries.

The engine has no RAW decoder, so a RAW that is a photo of its own (a lone RAW, no JPEG of the same
name beside it) is decoded from the full-size JPEG the camera stored inside it. The RAW stays the
photo's original: its key is what the row records and what is shown and downloaded. The picture is
made once per RAW content by the front's ``raw_preview`` call
(:meth:`~src.clients.photo_path.PhotoPathClient.raw_preview`) and kept at
``store/projects/<key>/derived/raw_previews/<sha256[0:2]>/<sha256>.jpg``
(:func:`~src.domain.storage_keys.raw_preview_key`), so a second decode of the same RAW reads the
file and calls nothing.

:func:`decode_input` is the one place that decides, for every caller of the engine
(:func:`~src.services.curation.ingest_gpu_decode.call_engine` and
:func:`~src.services.engine_inference.run`). A file counts as a RAW candidate by its name
(:func:`~src.domain.raw_formats.is_raw_candidate`) and the front decides by its content: a candidate
that ExifTool does not read as a camera RAW or a picture, or a RAW with no JPEG, is refused with the
reason (:class:`RawPreviewError`), never guessed. Two kinds of candidate are decoded as they are: a
file the front reads as a picture format the engine decodes (a Raspberry Pi ``.raw`` or a phone's
``.dng`` that is a JPEG), and a TIFF (``.tif``, ``.tiff``) that is no RAW, which the engine decodes
itself like any other photo.
"""

from __future__ import annotations

import asyncio
from pathlib import PurePosixPath
from typing import TypeGuard

from src.clients import photo_path, photo_path_errors
from src.clients.storage.roots import build_rooted_store
from src.config.project_context import current_project_key
from src.config.storage import storage_root_paths
from src.domain.content_ref import PhotoFile
from src.domain.raw_formats import TIFF_SUFFIXES, is_raw_candidate
from src.domain.storage_keys import raw_preview_key


NOT_A_RAW = 'not_a_raw'
NO_EMBEDDED_JPEG = 'no_embedded_jpeg'
#: The refusals of the front that name the file: a retry gives the same answer.
REFUSALS = frozenset({NOT_A_RAW, NO_EMBEDDED_JPEG})
#: The front could not answer now (busy, ExifTool down, store failing): a retry later can succeed.
UNAVAILABLE = 'unavailable'
#: The file is gone or unreadable.
UNREADABLE = 'unreadable'
_UNREADABLE_KINDS = frozenset({'not_found', 'not_readable', 'bad_key', 'not_allowed'})


class RawPreviewError(Exception):
    """A camera RAW gave no picture: ``kind`` is :data:`NOT_A_RAW`, :data:`NO_EMBEDDED_JPEG`,
    :data:`UNAVAILABLE` or :data:`UNREADABLE`; ``detail`` names the file and says why."""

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


async def decode_input(photo: bytes | PhotoFile) -> bytes | PhotoFile:
    """What to hand the engine for ``photo``: the picture inside a camera RAW as bytes, else
    ``photo`` itself (bytes the client sent, or a file the engine reads by its key).

    Raises:
        RawPreviewError: ``photo`` is a RAW candidate and gave no picture (see its ``kind``).
    """
    if not is_raw_candidate_file(photo):
        return photo
    project = current_project_key()
    kept = await asyncio.to_thread(_read, raw_preview_key(project, photo.content.sha256))
    if kept is not None:
        return kept
    try:
        [answer] = await photo_path.get_photo_path_client().raw_preview(project, [photo.key])
    except (
        photo_path_errors.PhotoPathUnavailableError,
        photo_path_errors.PhotoPathCallError,
    ) as exc:
        raise RawPreviewError(UNAVAILABLE, f'{photo.key}: the front did not answer: {exc}') from exc
    if isinstance(answer, photo_path_errors.PhotoPathError):
        if answer.kind == NOT_A_RAW and PurePosixPath(photo.key).suffix.lower() in TIFF_SUFFIXES:
            return photo  # a TIFF that is no RAW is a picture the engine decodes itself
        raise _error(photo, answer)
    if answer.key is None:
        return photo  # a JPEG, PNG, ... with a RAW name: the engine decodes it by its content
    made = await asyncio.to_thread(_read, answer.key)
    if made is None:
        msg = f'{photo.key}: the front kept no picture at {answer.key}'
        raise RawPreviewError(UNAVAILABLE, msg)
    return made
