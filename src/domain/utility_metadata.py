"""Utility by metadata: a photo the file itself says is a screen capture or a scan.

Memories keep screenshots, receipts and documents out. The meanings rule (``utility`` kind) reads the
picture; this rule reads what the file says about itself, so a capture is kept out even when the picture
looks like a photo. Four rules, each from a fact a screen-capture or scan tool leaves behind:

* ``software``: the Software tag (EXIF ``IFD0:Software``, ExifTool tag 0x0131) names a capture or scanner tool;
* ``file_name``: the file's own name is the tool's default name (``Screenshot ...``, ``Screen Shot ...``, ``Scan 12``);
* ``format``: no camera make and no camera model, and a PNG or WebP file (a camera writes JPEG, HEIC or RAW);
* ``screen_size``: no camera make and no camera model, and the pixel size of a phone screen.

A photo with a camera make or model is never judged by ``format`` or ``screen_size``. The patterns are the
common subset of Python ``re`` and PostgreSQL's ARE, so ``src.db.queries.library_filter.meanings`` builds the
same test in SQL from them; the numbers of what each rule catches and wrongly catches are in
``scripts/bench/library_eval_utility_metadata.py``.
"""

from __future__ import annotations

import re
from typing import Final


#: The last path part of a name, with ``/`` or ``\`` as separator (a folder ingest stores the path).
BASENAME_PATTERN: Final = r'[^/\\]+$'
#: Tool default names. A name with ``scan`` needs a non-letter before it, so ``Scandinavia`` is not one.
NAME_PATTERN: Final = (
    r'(screenshot|screen[ _-]?shot|screen[ _-]?capture|camscanner'
    r'|(^|[^a-z])scan[ _-]?[0-9]|(^|[^a-z])scanned)'
)
SOFTWARE_PATTERN: Final = (
    r'(snagit|greenshot|sharex|lightshot|snipping tool|screenshot|screen capture|camscanner'
    r'|adobe scan|office lens|genius scan|scansnap|naps2|tiny scanner)'
)
EXTENSION_PATTERN: Final = r'\.(png|webp)$'
#: Portrait pixel sizes of phone screens taller than 2:1, none a size a camera writes (source:
#: ios-resolution.com for iPhone, the vendors' spec sheets for Android).
SCREEN_SIZES: Final = frozenset(
    {
        (1125, 2436), (1170, 2532), (1179, 2556), (1206, 2622), (1242, 2688), (1260, 2736),
        (1284, 2778), (1290, 2796), (1320, 2868), (828, 1792),
        (1080, 2400), (1080, 2340), (1080, 2412), (1080, 2280), (1440, 3200), (1440, 3120),
        (1440, 3088),
    }
)  # fmt: skip

_BASENAME = re.compile(BASENAME_PATTERN)
_NAME = re.compile(NAME_PATTERN, re.IGNORECASE)
_SOFTWARE = re.compile(SOFTWARE_PATTERN, re.IGNORECASE)
_EXTENSION = re.compile(EXTENSION_PATTERN, re.IGNORECASE)


def screen_size_sql_pairs() -> str:
    """The sizes as the SQL row list ``(w, h), ...`` with both orientations."""
    pairs = sorted(SCREEN_SIZES | {(h, w) for w, h in SCREEN_SIZES})
    return ', '.join(f'({w}, {h})' for w, h in pairs)


def utility_by_metadata(
    *,
    camera_make: str | None,
    camera_model: str | None,
    software: str | None,
    file_name: str | None,
    width: int,
    height: int,
) -> str | None:
    """The rule that marks the photo as a capture or a scan (``software``, ``file_name``, ``format``,
    ``screen_size``), or ``None``."""
    found = _BASENAME.search(file_name) if file_name else None
    base = found[0] if found else None
    if software and _SOFTWARE.search(software):
        return 'software'
    if base and _NAME.search(base):
        return 'file_name'
    if camera_make or camera_model:
        return None
    if base and _EXTENSION.search(base):
        return 'format'
    if (width, height) in SCREEN_SIZES or (height, width) in SCREEN_SIZES:
        return 'screen_size'
    return None


__all__ = [
    'BASENAME_PATTERN',
    'EXTENSION_PATTERN',
    'NAME_PATTERN',
    'SCREEN_SIZES',
    'SOFTWARE_PATTERN',
    'screen_size_sql_pairs',
    'utility_by_metadata',
]
