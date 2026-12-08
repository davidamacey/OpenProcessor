"""The names of derived files: a crop of one object, a thumbnail of a photo.

The engine (Rust) writes every derived file and Python computes the same key to read or erase it,
so the two languages keep one rule. ``contracts/json/derived_key_cases.json`` (generated from this
module by ``scripts/codegen/derived_key_cases.py``) holds
``engine/crates/frame_engine/src/photo/derived_files.rs`` to it case by case.

A derived file's key inside the store is
``projects/<project key>/derived/<kind>/<image id>/<name>``; the image id is the photo's wire id.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import TYPE_CHECKING, NamedTuple


if TYPE_CHECKING:
    from collections.abc import Sequence

#: The kinds the engine writes; the store holds later chapters' kinds beside them.
CROPS = 'crops'
THUMBS = 'thumbs'

#: The JPEG a camera RAW carries, kept once per RAW content (``raw_preview_path``).
RAW_PREVIEWS = 'raw_previews'

#: A photo's wire id.
IMAGE_ID = re.compile(r'[0-9a-f]{32}')
#: A content hash as the store names an original.
SHA256 = re.compile(r'[0-9a-f]{64}')
#: The plain source-size crop's variant.
PLAIN_VARIANT = '0'
#: ``<box id>_<variant>.jpg``
CROP_NAME = re.compile(r'[0-9a-f]{16}_(?:0|[0-9a-f]{8})\.jpg')

#: Bounds of the three numbers of a crop variant; the engine refuses a cut outside them.
MAX_PAD = 2.0
MAX_CUT_MIN_SIDE = 4096
#: The image editor zooms to 8192 (``frontend/src/lib/components/editor/EditorCanvas.svelte``).
MAX_CUT_MAX_SIDE = 8192


class Rendition(NamedTuple):
    """A thumbnail: the long side in pixels and the JPEG quality."""

    name: str
    long_side: int
    quality: int


#: The thumbnails, smallest first. ``engine/crates/frame_engine/src/photo/derived_files.rs`` has the same table.
RENDITIONS: tuple[Rendition, ...] = (
    Rendition('grid_360', 360, 80),
    Rendition('mid_720', 720, 85),
    Rendition('preview_1600', 1600, 85),
)


class JpegClass(NamedTuple):
    """The JPEG settings of a request's thumbnails: ``quality`` replaces each rendition's own when it is
    set, and ``chroma`` is the subsampling (``420`` or ``444``)."""

    name: str
    quality: int | None
    chroma: str


#: What the engine's ``derived.jpeg_class`` names (``JpegClass`` in
#: ``engine/crates/frame_engine/src/photo/derived_files.rs``). A photo's thumbnails keep their table's quality
#: and 4:2:0 chroma; a video's poster, which is the picture its colour is judged by, is q90 4:4:4.
JPEG_CLASSES: tuple[JpegClass, ...] = (
    JpegClass('photo', None, '420'),
    JpegClass('poster', 90, '444'),
)
PHOTO_JPEG = JPEG_CLASSES[0].name
POSTER_JPEG = JPEG_CLASSES[1].name


def check_jpeg_class(name: str) -> str:
    """``name`` itself, or ``ValueError`` when it is not one of :data:`JPEG_CLASSES`."""
    if name not in {c.name for c in JPEG_CLASSES}:
        raise ValueError(f'unknown JPEG class {name!r}')
    return name


def check_image_id(image_id: str) -> str:
    """The wire id itself, or ``ValueError`` when it is not 32 lowercase hexadecimal characters."""
    if not isinstance(image_id, str) or not IMAGE_ID.fullmatch(image_id):
        raise ValueError(f'an image id is 32 lowercase hex characters, got {image_id!r}')
    return image_id


#: Hex digits of the content hash a served url carries as ``c``.
CACHE_KEY_LENGTH = 12


def cache_key(content_sha256: bytes | None, imohash: bytes) -> str:
    """The key a served picture url carries as ``c=<key>``: the first 12 hex digits of the photo's
    ``content_sha256``, else of its ``imohash``.

    A photo edited in place keeps its ``image_id`` and its derived files are rendered again from the
    new bytes, so the url of an unchanged id must change with the content or a browser keeps the old
    picture (the routes serve ``immutable`` responses; RFC 8246).

    The phone feed serves the same string as ``content_etag``, in SQL as
    ``left(encode(coalesce(content_sha256, imohash), 'hex'), 12)`` (``S2_EXTRAS`` of the phone feed's
    read, ``src/db/repos/phone_sync.py``), so a ``c=`` of a url and a phone ``content_etag`` are one rule.
    """
    return cache_key_of_hex(None if content_sha256 is None else content_sha256.hex(), imohash.hex())


def cache_key_of_hex(content_sha256: str | None, imohash: str) -> str:
    """:func:`cache_key` of hashes already written as hex (a ``PhotoSource``, a ``ContentRef``)."""
    return (content_sha256 or imohash)[:CACHE_KEY_LENGTH]


def raw_preview_path(sha256: str) -> str:
    """The embedded JPEG of the RAW whose content has ``sha256``, relative to the project's derived
    folder: ``raw_previews/<sha256[0:2]>/<sha256>.jpg`` (``StorageKey::raw_preview`` in
    ``engine/crates/op_storage/src/keys.rs`` names the same file)."""
    if not isinstance(sha256, str) or not SHA256.fullmatch(sha256):
        raise ValueError(f'a SHA-256 is 64 lowercase hex characters, got {sha256!r}')
    return f'{RAW_PREVIEWS}/{sha256[:2]}/{sha256}.jpg'


def derived_dir(project_key: int) -> str:
    """``projects/<project key>/derived``, the engine's ``dir`` input (relative to the store root)."""
    if isinstance(project_key, bool) or not isinstance(project_key, int) or project_key < 1:
        raise ValueError(f'a project key is a positive int, got {project_key!r}')
    return f'projects/{project_key}/derived'


def box_id(box: Sequence[float]) -> str:
    """The first 16 hex characters of the SHA-256 of ``x1:y1:x2:y2``, each coordinate of the
    normalised box written with exactly four decimals."""
    if len(box) != 4 or not all(math.isfinite(v) for v in box):
        raise ValueError(f'a box is four finite numbers, got {box!r}')
    text = ':'.join(f'{v:.4f}' for v in box)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def check_cut(pad: float, min_side: int, max_side: int) -> None:
    """``ValueError`` unless the three numbers of a crop variant are inside the bounds."""
    if not (isinstance(pad, int | float) and not isinstance(pad, bool) and 0 <= pad <= MAX_PAD):
        raise ValueError(f'pad is a number from 0 to {MAX_PAD}, got {pad!r}')
    for name, side, bound in (
        ('min_side', min_side, MAX_CUT_MIN_SIDE),
        ('max_side', max_side, MAX_CUT_MAX_SIDE),
    ):
        if isinstance(side, bool) or not isinstance(side, int) or not 0 <= side <= bound:
            raise ValueError(f'{name} is an int from 0 to {bound}, got {side!r}')


def variant(pad: float = 0.0, min_side: int = 0, max_side: int = 0) -> str:
    """``0`` for the plain source-size crop (no padding, no size bound), else the first 8 hex
    characters of the SHA-256 of the three numbers as JSON with sorted keys. ``pad`` is written
    as a float, so ``1`` and ``1.0`` name the same file."""
    check_cut(pad, min_side, max_side)
    pad = float(pad)
    if pad == 0.0 and min_side == 0 and max_side == 0:
        return PLAIN_VARIANT
    text = json.dumps({'max_side': max_side, 'min_side': min_side, 'pad': pad}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:8]


def crop_name(box: Sequence[float], pad: float = 0.0, min_side: int = 0, max_side: int = 0) -> str:
    """The file name of a crop: ``<box id>_<variant>.jpg``."""
    return f'{box_id(box)}_{variant(pad, min_side, max_side)}.jpg'


def rendition(name: str) -> Rendition:
    """The thumbnail called ``name`` (``grid_360``), or ``ValueError``."""
    for entry in RENDITIONS:
        if entry.name == name:
            return entry
    raise ValueError(f'unknown rendition {name!r}')


def rendition_file_name(name: str) -> str:
    """The file name of a thumbnail: ``<name>.jpg``."""
    return f'{rendition(name).name}.jpg'
