"""The tag values of an exported XMP sidecar and the key it is kept under.

A sidecar holds what a person changed or the library serves for one photo: the capture time with
its offset, the position (under the project's location policy), the title, the caption and the
keywords. Favourites have no standard tag and are not written. Names and value formats are the ones
ExifTool takes (https://exiftool.org/TagNames/XMP.html); ExifTool writes the file, nothing here
serialises XMP. ``engine/crates/op_media/src/sidecar`` lists the tags a sidecar may hold and refuses any
other, so this module and that list move together.

A date is ExifTool's ``YYYY:MM:DD HH:MM:SS`` with the offset (``+02:00``) when it is known: XMP has no
separate offset tag, its dates carry one. Latitude and longitude are signed decimal degrees
(ExifTool writes XMP's ``deg,min.mmN`` text and a sign becomes N/S or E/W); an altitude below sea
level is its size with ``GPSAltitudeRef`` 1.

The same builder makes the tags written **into an exported copy** (:func:`copy_tags`, plan 17 section 9). A copy
differs from a sidecar in four things only: the keyword list and the caption go through ExifTool's Metadata Working
Group tags (``MWG:Keywords`` and ``MWG:Description``, which also fill the EXIF and IPTC fields a file already holds,
https://exiftool.org/TagNames/MWG.html), the capture time is the EXIF pair (``DateTimeOriginal`` and
``OffsetTimeOriginal``) beside ``photoshop:DateCreated``, the position is not a tag but its own field of the front
call (it follows the location choice there), and ``strip`` writes nothing at all. What every file that leaves the app
may say about people is decided here too (:func:`people_may_be_written`).

The named faces of a photo are one structure tag, the Metadata Working Group's ``RegionInfo``
(https://exiftool.org/TagNames/MWG.html#Regions), written in ExifTool's structure syntax
(https://exiftool.org/struct.html#Write): ``{Field=value,List=[{...},{...}]}``. A value is escaped
with a pipe before each of ``| , [ ] { }``, so a name with any of them is one value.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.domain.accepted_formats import rows_of_kind
from src.domain.capture_metadata import (
    EXPORT_COPY_DESCRIPTION_TAG as COPY_DESCRIPTION_TAG,
    EXPORT_COPY_KEYWORDS_TAG as COPY_KEYWORDS_TAG,
    EXPORT_CREATOR,
    EXPORT_CREDIT_TAG as CREDIT_TAG,
    EXPORT_EXIF_DATE_TAG as EXIF_DATE_TAG,
    EXPORT_EXIF_OFFSET_TAG as EXIF_OFFSET_TAG,
    EXPORT_ORIGIN_PREFIX,
    EXPORT_PERSON_TAG as PERSON_TAG,
    EXPORT_RATING_TAG as RATING_TAG,
    EXPORT_RIGHTS_TAG as RIGHTS_TAG,
    EXPORT_USAGE_TERMS_TAG as USAGE_TERMS_TAG,
    XMP_ALTITUDE_REF_TAG as ALTITUDE_REF_TAG,
    XMP_ALTITUDE_TAG as ALTITUDE_TAG,
    XMP_CREATOR_NAME_TAG as CREATOR_TAG,
    XMP_CREATOR_TOOL_TAG as CREATOR_TOOL_TAG,
    XMP_DATE_CREATED_TAG as DATE_CREATED_TAG,
    XMP_DATE_TAG as DATE_TAG,
    XMP_DESCRIPTION_TAG as DESCRIPTION_TAG,
    XMP_HIERARCHY_TAG as HIERARCHY_TAG,
    XMP_IDENTIFIER_TAG as IDENTIFIER_TAG,
    XMP_LATITUDE_TAG as LATITUDE_TAG,
    XMP_LONGITUDE_TAG as LONGITUDE_TAG,
    XMP_REGION_INFO_TAG as REGION_TAG,
    XMP_SUBJECT_TAG as SUBJECT_TAG,
    XMP_TITLE_TAG as TITLE_TAG,
    CaptureLocation,
)
from src.domain.location_policy import coarse_location
from src.domain.raw_formats import RAW_SUFFIXES


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Iterable, Mapping, Sequence
    from typing import Any

#: Keyword paths are ``Travel/Portugal``; the hierarchical tag joins levels with ``|``.
KEYWORD_SEPARATOR: Final = '/'
HIERARCHY_SEPARATOR: Final = '|'

_STRUCT_SPECIALS: Final = frozenset('|,[]{}')

#: The XMP ``Rating`` of a favourite and of a reject (the XMP specification: -1 means rejected).
RATING_FAVOURITE: Final = 5
RATING_REJECT: Final = -1
PICK_REJECT: Final = 'reject'

#: The media types of the files ExifTool writes tags into a copy of (https://exiftool.org/#supported, the "Write"
#: column); the suffixes are the accepted-formats table's rows of these types, less the ones below, plus DNG. A RAW
#: other than DNG gets an XMP sidecar instead, and any other format is packed without tags.
_EMBED_MEDIA_TYPES: Final = frozenset(
    {'image/jpeg', 'image/heic', 'image/heif', 'image/tiff', 'image/png', 'image/webp'}
)
#: Rows of those types that are packed as stored, with no tags (a picture with a trailer, a sensor TIFF).
_PACKED_AS_STORED: Final = frozenset({'.mpo', '.insp', '.sti'})
EMBED_SUFFIXES: Final = frozenset(
    {
        row.extension
        for row in rows_of_kind('photo')
        if row.media_type in _EMBED_MEDIA_TYPES and row.extension not in _PACKED_AS_STORED
    }
    | {'.dng'}
)

TAGS_INSIDE: Final = 'inside'
TAGS_SIDECAR: Final = 'sidecar'
TAGS_NONE: Final = 'none'

SIDECARS_DIR: Final = 'sidecars'
SOURCE_PREFIX: Final = 'source/'
XMP_SUFFIX: Final = '.xmp'


@dataclass(frozen=True)
class ExportTemplate:
    """The creator, rights, credit and usage terms a person wants on every exported file (empty fields are not
    written)."""

    creator: str | None = None
    rights: str | None = None
    credit: str | None = None
    usage_terms: str | None = None


@dataclass(frozen=True)
class CopyPosition:
    """The position a copy is given (signed decimal degrees, metres): the front writes it as the GPS tags."""

    latitude: float
    longitude: float
    altitude_m: float | None = None


@dataclass(frozen=True)
class CopyTags:
    """What an exported copy is given: tags, and a position that follows the location choice."""

    tags: dict[str, list[str]]
    position: CopyPosition | None


def tag_target(suffix: str) -> str:
    """Where the tags of an exported original go by the file's suffix (lower case, with the dot): ``inside`` the copy
    for a format ExifTool writes, an XMP ``sidecar`` for any other camera RAW (the RAW itself is never written),
    ``none`` for a format with no place for them."""
    if suffix in EMBED_SUFFIXES:
        return TAGS_INSIDE
    return TAGS_SIDECAR if suffix in RAW_SUFFIXES else TAGS_NONE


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


def people_may_be_written(*, faces_on: bool, faces_action: str, choice: str) -> bool:
    """Whether a file that leaves the app may name the people in it (plan 15 section 4.10): face recognition is on,
    the ``exports`` faces action is ``show`` and the location choice is not ``strip``. ``choice`` is the zip's
    (``keep``, ``coarse``, ``drop`` or ``strip``); a sidecar of the library export passes ``keep``."""
    return faces_on and faces_action == 'show' and choice != 'strip'


def rating_of(*, favourite: bool, pick: str) -> int | None:
    """The XMP rating of a photo's marks: -1 for a reject (it wins over a favourite), 5 for a favourite, else none."""
    if pick == PICK_REJECT:
        return RATING_REJECT
    return RATING_FAVOURITE if favourite else None


def _template_tags(template: ExportTemplate | None) -> dict[str, list[str]]:
    if template is None:
        return {}
    pairs = (
        (CREATOR_TAG, template.creator),
        (RIGHTS_TAG, template.rights),
        (CREDIT_TAG, template.credit),
        (USAGE_TERMS_TAG, template.usage_terms),
    )
    return {tag: [text] for tag, value in pairs if (text := _clean(value)) is not None}


def _marks_and_people(
    rating: int | None, people: Sequence[str], region_info: Mapping[str, Any] | None
) -> dict[str, list[str]]:
    tags: dict[str, list[str]] = {}
    if rating is not None:
        tags[RATING_TAG] = [str(rating)]
    names = sorted({n.strip() for n in people if n.strip()})
    if names:
        tags[PERSON_TAG] = names
    if region_info:
        tags[REGION_TAG] = [structure_value(dict(region_info))]
    return tags


def _offset_text(offset_minutes: int) -> str:
    sign = '+' if offset_minutes >= 0 else '-'
    hours, minutes = divmod(abs(offset_minutes), 60)
    return f'{sign}{hours:02d}:{minutes:02d}'


def _offset_of(taken_local: dt.datetime, taken_utc: dt.datetime | None) -> int | None:
    return None if taken_utc is None else round((taken_local - taken_utc).total_seconds() / 60)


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
    rating: int | None = None,
    people: Sequence[str] = (),
    template: ExportTemplate | None = None,
) -> dict[str, list[str]]:
    """The tag values of one photo's sidecar, empty when the photo has nothing to write.

    ``taken_local`` and ``taken_utc`` are the served times (``photo_state``); their difference is
    the offset. ``altitude_m`` belongs to ``lat``/``lon`` and is passed only when it is the
    position's own. ``origin`` is the exporting library's public id: a sidecar that has any value
    also names its maker and that library (:func:`marker_tags`). ``region_info`` is the MWG region
    structure of the photo's named faces (:func:`~src.domain.face_regions.export_regions`), given
    only when the library exports face regions. ``rating`` (:func:`rating_of`), ``people`` (the names,
    given only where :func:`people_may_be_written`) and ``template`` are written as they are given.
    """
    tags: dict[str, list[str]] = {}
    if taken_local is not None:
        stamp = _stamp(taken_local, _offset_of(taken_local, taken_utc))
        tags[DATE_TAG] = [stamp]
        tags[DATE_CREATED_TAG] = [stamp]
    tags.update(_position(lat, lon, altitude_m, location_policy))
    for tag, value in ((TITLE_TAG, _clean(title)), (DESCRIPTION_TAG, _clean(caption))):
        if value is not None:
            tags[tag] = [value]
    tags.update(_keywords(keyword_paths))
    tags.update(_marks_and_people(rating, people, region_info))
    tags.update(_template_tags(template))
    return {**tags, **marker_tags(origin)} if tags else tags


def _copy_position(
    choice: str, lat: float | None, lon: float | None, altitude_m: float | None
) -> CopyPosition | None:
    """The position a copy is given under ``choice``: the stored one under ``keep``, rounded to the coarse grid
    (no altitude) under ``coarse``, none under ``drop`` and ``strip``."""
    if lat is None or lon is None or choice not in {'keep', 'coarse'}:
        return None
    place = CaptureLocation(latitude=lat, longitude=lon, altitude_m=altitude_m)
    if choice == 'coarse':
        coarse = coarse_location(place)
        if coarse is None:
            return None
        place = coarse
    return CopyPosition(place.latitude, place.longitude, place.altitude_m)


def copy_tags(
    *,
    choice: str,
    taken_local: dt.datetime | None,
    taken_utc: dt.datetime | None,
    lat: float | None,
    lon: float | None,
    altitude_m: float | None,
    title: str | None,
    caption: str | None,
    keyword_paths: Sequence[str],
    rating: int | None = None,
    people: Sequence[str] = (),
    region_info: Mapping[str, Any] | None = None,
    template: ExportTemplate | None = None,
) -> CopyTags:
    """What an exported copy of one photo is given under the location ``choice`` (the rules of
    :func:`sidecar_tags`, in the copy's tag names); nothing at all under ``strip``, whatever else is given.

    ``people`` and ``region_info`` are the caller's, passed only where :func:`people_may_be_written`; the
    position is what ``choice`` allows of the stored one. A plate is never a field of this function."""
    if choice == 'strip':
        return CopyTags({}, None)
    tags: dict[str, list[str]] = {}
    if taken_local is not None:
        offset = _offset_of(taken_local, taken_utc)
        tags[EXIF_DATE_TAG] = [taken_local.strftime('%Y:%m:%d %H:%M:%S')]
        if offset is not None:
            tags[EXIF_OFFSET_TAG] = [_offset_text(offset)]
        tags[DATE_CREATED_TAG] = [_stamp(taken_local, offset)]
    title_text, caption_text = _clean(title), _clean(caption)
    if title_text is not None:
        tags[TITLE_TAG] = [title_text]
    if caption_text is not None:
        tags[COPY_DESCRIPTION_TAG] = [caption_text]
    for tag, values in _keywords(keyword_paths).items():
        tags[COPY_KEYWORDS_TAG if tag == SUBJECT_TAG else tag] = values
    tags.update(_marks_and_people(rating, people, region_info))
    tags.update(_template_tags(template))
    return CopyTags(tags, _copy_position(choice, lat, lon, altitude_m))


def tags_wire(tags: Mapping[str, Sequence[str]]) -> dict[str, str | list[str]]:
    """The tags as the front's call takes them: one value is a string, a list tag a list."""
    return {tag: values[0] if len(values) == 1 else list(values) for tag, values in tags.items()}
