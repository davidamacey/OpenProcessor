"""Whether a photo is HDR, and how, read from the tags ExifTool printed for it (no pixel is read).

The order is fixed: a gain map first, then a PQ or HLG transfer characteristic of a HEIF or AVIF still,
then ``none``. A file ExifTool printed no ``File:MIMEType`` for (an unreadable file, an outage) has no
tag table, so its kind is ``None``: unknown, never a guess.

Pages: Adobe's gain map XMP (``XMP-hdrgm``) and Apple's (``XMP-HDRGainMap``,
https://exiftool.org/TagNames/XMP.html), the HEIF/AVIF colour information
(``QuickTime:TransferCharacteristics``, ITU-T H.273 codes 16 = PQ and 18 = HLG) and the auxiliary
image type (``QuickTime:AuxiliaryImageType``, https://exiftool.org/TagNames/QuickTime.html), the ``tmap``
brand that HEIF/AVIF files with an ISO 21496-1 tone map item list among their compatible brands.

``crs:HDREditMode``, ``GCamera:HDRPMakerNote`` and ``Apple:HDRHeadroom`` are never signals: they are
set on files that are not HDR.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Final


if TYPE_CHECKING:
    from src.domain.phone_words import HdrKind


MIME_TAG: Final = 'File:MIMEType'
#: Adobe's gain map version, in the XMP of the primary image of an Ultra HDR JPEG or a gain map AVIF.
ADOBE_GAIN_MAP_TAG: Final = 'XMP-hdrgm:Version'
#: Apple's gain map version, in the XMP of the gain map image. The gain map is the second image of an
#: Apple JPEG, so the front reads the embedded images (``-ee3``) when the first read shows several
#: pictures and no other gain map signal, and merges the value under this key.
APPLE_GAIN_MAP_TAG: Final = 'XMP-HDRGainMap:HDRGainMapVersion'
AUX_TYPE_TAG: Final = 'QuickTime:AuxiliaryImageType'
BRANDS_TAG: Final = 'QuickTime:CompatibleBrands'
TRANSFER_TAG: Final = 'QuickTime:TransferCharacteristics'
#: The count of images of a JPEG's multi-picture file (Apple and Google keep the gain map as the second).
MPF_COUNT_TAG: Final = 'MPF0:NumberOfImages'

#: The tags the first read asks for, besides the capture tags (they never count as "the file has a
#: capture tag": ``File:MIMEType`` is printed for every readable file).
HDR_TAGS: Final[tuple[str, ...]] = (
    MIME_TAG,
    ADOBE_GAIN_MAP_TAG,
    APPLE_GAIN_MAP_TAG,
    AUX_TYPE_TAG,
    BRANDS_TAG,
    TRANSFER_TAG,
    MPF_COUNT_TAG,
)
_STILL_MIMES: Final = frozenset({'image/heic', 'image/heif', 'image/avif'})
_PQ: Final = 16
_HLG: Final = 18
_TMAP_BRAND: Final = 'tmap'
_AUX_GAIN_MAP: Final = 'hdrgainmap'


def _has(tags: dict[str, Any], key: str) -> bool:
    return tags.get(key) is not None


def _has_brand(value: Any, brand: str) -> bool:
    items = value if isinstance(value, list) else [value]
    return any(isinstance(b, str) and b.strip() == brand for b in items)


def _is_gain_map(tags: dict[str, Any]) -> bool:
    aux = tags.get(AUX_TYPE_TAG)
    return (
        _has(tags, ADOBE_GAIN_MAP_TAG)
        or _has(tags, APPLE_GAIN_MAP_TAG)
        or (isinstance(aux, str) and _AUX_GAIN_MAP in aux.lower())
        or _has_brand(tags.get(BRANDS_TAG), _TMAP_BRAND)
    )


def _transfer(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def hdr_kind(tags: dict[str, Any]) -> HdrKind | None:
    """``gain_map``, ``pq``, ``hlg`` or ``none`` for the file the ``tags`` describe; ``None`` when
    ExifTool printed no tag table for it."""
    mime = tags.get(MIME_TAG)
    if not isinstance(mime, str):
        return None
    if _is_gain_map(tags):
        return 'gain_map'
    if mime.strip().lower() in _STILL_MIMES:
        transfer = _transfer(tags.get(TRANSFER_TAG))
        if transfer == _PQ:
            return 'pq'
        if transfer == _HLG:
            return 'hlg'
    return 'none'
