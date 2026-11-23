"""Apple edit recipes (``IMG_1234.AAE``): the format, its version and the adjustments an edit made.

An ``.AAE`` file is an XML property list. ``adjustmentData`` is the edit itself: for the format
``com.apple.photo`` a raw-deflate JSON document whose ``adjustments`` list holds one entry per
adjustment (``identifier`` ``Crop``, ``SmartTone``, ...), for ``com.apple.video.slomo`` a binary
property list. Only the standard library reads them (``plistlib``, ``zlib``): the file is read, never
trusted. Nothing is applied here: a recipe is recorded, and a format or version this code does not know
is recorded as read.
"""

from __future__ import annotations

import json
import plistlib
import zlib
from typing import Any, Final


AAE_MAX_BYTES: Final = 1024 * 1024
ADJUSTMENT_DATA_MAX_BYTES: Final = 8 * 1024 * 1024
PHOTO_FORMAT: Final = 'com.apple.photo'
_RAW_DEFLATE: Final = -zlib.MAX_WBITS


class AaeError(ValueError):
    """The file is not an edit recipe this code can read, with the reason in the message."""


def _adjustment_identifiers(data: bytes) -> list[str]:
    inflater = zlib.decompressobj(_RAW_DEFLATE)
    try:
        raw = inflater.decompress(data, ADJUSTMENT_DATA_MAX_BYTES)
    except zlib.error as exc:
        msg = f'adjustmentData is not raw deflate: {exc}'
        raise AaeError(msg) from exc
    if inflater.unconsumed_tail:
        msg = f'adjustmentData holds more than {ADJUSTMENT_DATA_MAX_BYTES} bytes'
        raise AaeError(msg)
    try:
        document = json.loads(raw)
    except ValueError as exc:
        msg = f'adjustmentData is not JSON: {exc}'
        raise AaeError(msg) from exc
    adjustments = document.get('adjustments') if isinstance(document, dict) else None
    if not isinstance(adjustments, list):
        return []
    return [
        a['identifier']
        for a in adjustments
        if isinstance(a, dict) and isinstance(a.get('identifier'), str)
    ]


def parse_aae(data: bytes) -> dict[str, Any]:
    """``{'format', 'version', 'adjustments'}`` of an edit recipe: the format identifier and version
    strings as written, and the adjustment identifiers in order (empty for a format whose data is
    not the JSON of ``com.apple.photo``). Raises :class:`AaeError` for a file over
    :data:`AAE_MAX_BYTES`, one with an entity declaration, or one that is not a property list."""
    if len(data) > AAE_MAX_BYTES:
        msg = f'an edit recipe is at most {AAE_MAX_BYTES} bytes, this one has {len(data)}'
        raise AaeError(msg)
    if b'<!ENTITY' in data:
        msg = 'an edit recipe has no entity declaration'
        raise AaeError(msg)
    try:
        plist = plistlib.loads(data)
    except (plistlib.InvalidFileException, ValueError, OSError) as exc:
        msg = f'not a property list: {exc}'
        raise AaeError(msg) from exc
    if not isinstance(plist, dict):
        msg = 'an edit recipe is a property list dictionary'
        raise AaeError(msg)
    format_id = plist.get('adjustmentFormatIdentifier')
    version = plist.get('adjustmentFormatVersion')
    payload = plist.get('adjustmentData')
    adjustments = (
        _adjustment_identifiers(payload)
        if format_id == PHOTO_FORMAT and isinstance(payload, bytes)
        else []
    )
    return {
        'format': format_id if isinstance(format_id, str) else None,
        'version': version if isinstance(version, str) else None,
        'adjustments': adjustments,
    }
