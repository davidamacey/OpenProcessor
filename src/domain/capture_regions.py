"""The named face regions a file carries: the Python twin of ``native/op_media/src/capture/regions.rs``.

``parse_regions`` reads the structured tags of one ExifTool read (``-struct``): the Metadata Working
Group's ``XMP-mwg-rs:RegionInfo`` (https://exiftool.org/TagNames/MWG.html#Regions: ``AppliedToDimensions``
and a ``RegionList`` of items with an ``Area`` whose ``X``, ``Y`` are the centre, ``W``, ``H`` the size,
all normalised, a ``Name`` and a ``Type``) and, only when a file has no MWG list, Microsoft's
``XMP-MP:RegionInfoMP`` (https://exiftool.org/TagNames/Microsoft.html#RegionInfo: a ``Rectangle`` of
``x, y, w, h`` from the top left corner). Flattened, a region list loses its pairing of names and
areas (an unnamed region drops out of ``RegionName``), which is why the structure is read.

A region is kept as the file states it, against the *stored* image, before the EXIF orientation
(MWG Guidelines 2.0, quoted at https://exiftool.org/forum/index.php?topic=14046.0). The library
maps it to the displayed frame (:mod:`src.domain.face_regions`), because only it knows the photo.
"""

from __future__ import annotations

import math
from typing import Any, Final


REGION_TAGS: Final = ('XMP-mwg-rs:RegionInfo', 'XMP-MP:RegionInfoMP')
#: Flattened tags the first read asks for only to learn that the file has regions.
REGION_FLAG_TAGS: Final = ('XMP-mwg-rs:RegionType', 'XMP-MP:RegionPersonDisplayName')
REGIONS_MAX: Final = 200
_NAME_MAX: Final = 128


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value)
        except ValueError:
            return None
    else:
        return None
    return number if math.isfinite(number) else None


def _name(value: Any) -> str | None:
    if isinstance(value, int | float) and not isinstance(value, bool):
        value = str(value)
    if not isinstance(value, str):
        return None
    printable = ''.join(c for c in value if c.isprintable())
    return printable.strip()[:_NAME_MAX].strip() or None


def _items(value: Any) -> list[Any]:
    if value is None:
        return []
    return list(value) if isinstance(value, list) else [value]


def _unit(n: float | None) -> bool:
    return n is not None and 0.0 <= n <= 1.0


def _applied_to(info: dict[str, Any]) -> tuple[int, int] | None:
    dims = next(iter(_items(info.get('AppliedToDimensions'))), None)
    if not isinstance(dims, dict):
        return None
    sides: list[int] = []
    for key in ('W', 'H'):
        n = _number(dims.get(key))
        if n is None or n != int(n) or not 1 <= n <= 4294967295:
            return None
        sides.append(int(n))
    return sides[0], sides[1]


def _unit_box(*numbers: float | None) -> tuple[float, float, float, float] | None:
    """Four numbers (centre or corner, then size) when each is in 0 to 1 and the size is above 0."""
    x, y, w, h = numbers
    if x is None or y is None or w is None or h is None:
        return None
    if not (_unit(x) and _unit(y) and _unit(w) and _unit(h)) or w <= 0 or h <= 0:
        return None
    return x, y, w, h


def _mwg_region(item: Any, applied: tuple[int, int] | None) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    kind = _name(item.get('Type'))
    name = _name(item.get('Name'))
    area = item.get('Area')
    if kind is None or kind.lower() != 'face' or name is None or not isinstance(area, dict):
        return None
    unit = _name(area.get('Unit'))
    if unit is None or unit.lower() != 'normalized':
        return None
    box = _unit_box(*(_number(area.get(k)) for k in ('X', 'Y', 'W', 'H')))
    return None if box is None else _region(name, 'mwg', *box, applied)


def _mp_region(item: Any) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    name = _name(item.get('PersonDisplayName'))
    rectangle = item.get('Rectangle')
    if name is None or not isinstance(rectangle, str):
        return None
    parts = [_number(p.strip()) for p in rectangle.split(',')]
    if len(parts) != 4:
        return None
    box = _unit_box(*parts)
    if box is None:
        return None
    left, top, w, h = box
    x, y = left + w / 2, top + h / 2
    return _region(name, 'mp', x, y, w, h, None) if _unit(x) and _unit(y) else None


def _region(
    name: str,
    source: str,
    x: float,
    y: float,
    w: float,
    h: float,
    applied: tuple[int, int] | None,
) -> dict[str, Any]:
    return {
        'name': name,
        'source': source,
        'x': x,
        'y': y,
        'w': w,
        'h': h,
        'applied_w': None if applied is None else applied[0],
        'applied_h': None if applied is None else applied[1],
    }


def parse_regions(tags: dict[str, Any]) -> list[dict[str, Any]]:
    """The named face regions in ``tags`` (a read after the structured read): the MWG list's items
    of ``Type`` ``Face`` with a name and a valid normalised area, else Microsoft's named rectangles.
    At most :data:`REGIONS_MAX`, in file order."""
    found: list[dict[str, Any]] = []
    mwg, mp = tags.get(REGION_TAGS[0]), tags.get(REGION_TAGS[1])
    if isinstance(mwg, dict):
        applied = _applied_to(mwg)
        found = [r for item in _items(mwg.get('RegionList')) if (r := _mwg_region(item, applied))]
    elif isinstance(mp, dict):
        found = [r for item in _items(mp.get('Regions')) if (r := _mp_region(item))]
    return found[:REGIONS_MAX]
