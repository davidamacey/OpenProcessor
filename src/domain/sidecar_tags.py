"""The tag values of an exported XMP sidecar and the key it is kept under.

A sidecar holds what a person changed or the library serves for one photo: the capture time with
its offset, the position (under the project's location policy), the title, the caption and the
keywords. Favourites have no standard tag and are not written. Names and value formats are the ones
ExifTool takes (https://exiftool.org/TagNames/XMP.html); ExifTool writes the file, nothing here
serialises XMP. ``native/op_media/src/sidecar`` lists the tags a sidecar may hold and refuses any
other, so this module and that list move together.

A date is ExifTool's ``YYYY:MM:DD HH:MM:SS`` with the offset (``+02:00``) when it is known: XMP has no
separate offset tag, its dates carry one. Latitude and longitude are signed decimal degrees
(ExifTool writes XMP's ``deg,min.mmN`` text and a sign becomes N/S or E/W); an altitude below sea
level is its size with ``GPSAltitudeRef`` 1.

The named faces of a photo are one structure tag, the Metadata Working Group's ``RegionInfo``
(https://exiftool.org/TagNames/MWG.html#Regions), written in ExifTool's structure syntax
(https://exiftool.org/struct.html#Write): ``{Field=value,List=[{...},{...}]}``. A value is escaped
with a pipe before each of ``| , [ ] { }``, so a name with any of them is one value.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.domain.capture_metadata import (
    EXPORT_CREATOR,
    EXPORT_ORIGIN_PREFIX,
    XMP_ALTITUDE_REF_TAG as ALTITUDE_REF_TAG,
    XMP_ALTITUDE_TAG as ALTITUDE_TAG,
    XMP_CREATOR_TOOL_TAG as CREATOR_TOOL_TAG,
    XMP_DATE_CREATED_TAG as DATE_CREATED_TAG,
    XMP_DATE_TAG as DATE_TAG,
    XMP_DESCRIPTION_TAG as DESCRIPTION_TAG,
    XMP_HIERARCHY_TAG as HIERARCHY_TAG,
    XMP_IDENTIFIER_TAG as IDENTIFIER_TAG,
    XMP_LATITUDE_TAG as LATITUDE_TAG,
    XMP_LONGITUDE_TAG as LONGITUDE_TAG,
    XMP_SUBJECT_TAG as SUBJECT_TAG,
    XMP_TITLE_TAG as TITLE_TAG,
    CaptureLocation,
)
from src.domain.location_policy import coarse_location


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Iterable, Mapping, Sequence
    from typing import Any

#: Keyword paths are ``Travel/Portugal``; the hierarchical tag joins levels with ``|``.
KEYWORD_SEPARATOR: Final = '/'
HIERARCHY_SEPARATOR: Final = '|'

#: The tag a photo's named faces are written under (an allowed tag of the Rust writer).
REGION_TAG: Final = 'XMP-mwg-rs:RegionInfo'
_STRUCT_SPECIALS: Final = frozenset('|,[]{}')

SIDECARS_DIR: Final = 'sidecars'
SOURCE_PREFIX: Final = 'source/'
XMP_SUFFIX: Final = '.xmp'


class NotASourceKeyError(ValueError):
    """The key names no photo of a source folder, so it has no sidecar."""


def sidecar_relative(source_key: str) -> str:
    """The sidecar of the photo ``source/<root name>/<relative path>``: ``sidecars/<root name>/<relative
    path>.xmp``, the path below the project's derived folder.

    Raises:
        NotASourceKeyError: the key is not under ``source/``, or names no file below a root.
    """
    rest = source_key.removeprefix(SOURCE_PREFIX)
    if rest == source_key or '/' not in rest or rest.endswith('/'):
        msg = f'{source_key!r} is not the key of a photo in a source folder'
        raise NotASourceKeyError(msg)
    return f'{SIDECARS_DIR}/{rest}{XMP_SUFFIX}'


def sidecar_key(project_key: int, source_key: str) -> str:
    """The sidecar's key in the Rust store, ``projects/<project key>/derived/sidecars/...``."""
    return f'projects/{project_key}/derived/{sidecar_relative(source_key)}'


def _stamp(local: dt.datetime, offset_minutes: int | None) -> str:
    text = local.strftime('%Y:%m:%d %H:%M:%S')
    if local.microsecond:
        text += f'.{local.microsecond:06d}'.rstrip('0')
    if offset_minutes is None:
        return text
    sign = '+' if offset_minutes >= 0 else '-'
    hours, minutes = divmod(abs(offset_minutes), 60)
    return f'{text}{sign}{hours:02d}:{minutes:02d}'


def _clean(text: str | None) -> str | None:
    cleaned = (text or '').strip()
    return cleaned or None


def _position(
    lat: float | None, lon: float | None, altitude_m: float | None, policy: str
) -> dict[str, list[str]]:
    """The GPS tags the project's location policy lets leave the library: none under ``drop``,
    the coarse grid without an altitude under ``store_coarse``."""
    if lat is None or lon is None or policy == 'drop':
        return {}
    place = CaptureLocation(latitude=lat, longitude=lon, altitude_m=altitude_m)
    if policy == 'store_coarse':
        coarse = coarse_location(place)
        if coarse is None:
            return {}
        place = coarse
    tags = {
        LATITUDE_TAG: [f'{place.latitude:.8f}'],
        LONGITUDE_TAG: [f'{place.longitude:.8f}'],
    }
    if place.altitude_m is not None:
        tags[ALTITUDE_TAG] = [f'{abs(place.altitude_m):.3f}']
        tags[ALTITUDE_REF_TAG] = ['1' if place.altitude_m < 0 else '0']
    return tags


def _keywords(paths: Iterable[str]) -> dict[str, list[str]]:
    """The leaf of every path as a flat subject and the whole path, levels joined with ``|``, as
    Lightroom's hierarchical subject; both lists sorted and without repeats."""
    flat: set[str] = set()
    tree: set[str] = set()
    for path in paths:
        levels = [p.strip() for p in path.split(KEYWORD_SEPARATOR) if p.strip()]
        if levels:
            flat.add(levels[-1])
            tree.add(HIERARCHY_SEPARATOR.join(levels))
    if not flat:
        return {}
    return {SUBJECT_TAG: sorted(flat), HIERARCHY_TAG: sorted(tree)}


def structure_value(value: Any) -> str:
    """``value`` in ExifTool's structure syntax: a mapping is ``{key=value,...}``, a list
    ``[item,...]`` and anything else text with each special character escaped by a pipe."""
    if isinstance(value, dict):
        return '{' + ','.join(f'{k}={structure_value(v)}' for k, v in value.items()) + '}'
    if isinstance(value, list | tuple):
        return '[' + ','.join(structure_value(v) for v in value) + ']'
    text = f'{value:.6f}' if isinstance(value, float) else str(value)
    return ''.join(f'|{c}' if c in _STRUCT_SPECIALS else c for c in text)


def marker_tags(origin: str) -> dict[str, list[str]]:
    """What makes the file an OpenProcessor export: ``CreatorTool`` and an ``Identifier`` naming the
    library it came from. The reader (``capture_metadata``) keeps such a sidecar apart from a
    foreign tool's: its values are a person's edits, imported as claims into another library."""
    return {
        CREATOR_TOOL_TAG: [EXPORT_CREATOR],
        IDENTIFIER_TAG: [f'{EXPORT_ORIGIN_PREFIX}{origin}'],
    }


def sidecar_tags(
    *,
    taken_local: dt.datetime | None,
    taken_utc: dt.datetime | None,
    lat: float | None,
    lon: float | None,
    altitude_m: float | None,
    title: str | None,
    caption: str | None,
    keyword_paths: Sequence[str],
    location_policy: str,
    origin: str,
    region_info: Mapping[str, Any] | None = None,
) -> dict[str, list[str]]:
    """The tag values of one photo's sidecar, empty when the photo has nothing to write.

    ``taken_local`` and ``taken_utc`` are the served times (``photo_state``); their difference is
    the offset. ``altitude_m`` belongs to ``lat``/``lon`` and is passed only when it is the
    position's own. ``origin`` is the exporting library's public id: a sidecar that has any value
    also names its maker and that library (:func:`marker_tags`). ``region_info`` is the MWG region
    structure of the photo's named faces (:func:`~src.domain.face_regions.export_regions`), given
    only when the library exports face regions.
    """
    tags: dict[str, list[str]] = {}
    if taken_local is not None:
        offset = (
            None if taken_utc is None else round((taken_local - taken_utc).total_seconds() / 60)
        )
        stamp = _stamp(taken_local, offset)
        tags[DATE_TAG] = [stamp]
        tags[DATE_CREATED_TAG] = [stamp]
    tags.update(_position(lat, lon, altitude_m, location_policy))
    for tag, value in ((TITLE_TAG, _clean(title)), (DESCRIPTION_TAG, _clean(caption))):
        if value is not None:
            tags[tag] = [value]
    tags.update(_keywords(keyword_paths))
    if region_info:
        tags[REGION_TAG] = [structure_value(dict(region_info))]
    return {**tags, **marker_tags(origin)} if tags else tags


def tags_wire(tags: Mapping[str, Sequence[str]]) -> dict[str, str | list[str]]:
    """The tags as the front's call takes them: one value is a string, a list tag a list."""
    return {tag: values[0] if len(values) == 1 else list(values) for tag, values in tags.items()}
