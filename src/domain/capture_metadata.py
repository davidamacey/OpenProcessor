"""Capture metadata of one photo: when and with what it was taken, and where.

``parse_capture`` is pure: it takes the tag dictionary ExifTool prints for one file and returns a
:class:`CaptureMetadata`. The ExifTool call itself is the Rust front's (``engine/crates/op_media``, the
``capture`` call); Python never starts a reader.
The tags are requested with ``-json -n -G1``: numeric values (GPS as signed decimals), each key
prefixed by its family 1 group (``ExifIFD:DateTimeOriginal``, ``XMP-dc:Subject``,
``Composite:GPSLatitude``), so the EXIF, XMP, IPTC and QuickTime copies of a tag are told apart;
see https://exiftool.org/exiftool_pod.html (``-n``, ``-G``, ``-json``).

Rules (EXIF 3.0, CIPA DC-008, tag meanings in the research spatial plan 5.1):

* ``DateTimeOriginal`` (else ``CreateDate``, the digitising time) is the capture time, a wall-clock
  time without a zone. ``ModifyDate`` (IFD0 ``DateTime``) is the modification time and is never
  capture time.
* The UTC offset comes only from ``OffsetTimeOriginal`` (``OffsetTimeDigitized`` for the digitised
  time) or from the GPS UTC time (rounded to 15 minutes, accepted within -12:00..+14:00).
* (0, 0) and out-of-range coordinates are no location, and neither is a fix flagged void.
* A missing or garbled tag gives ``None`` for that field and never an exception: a malformed capture
  date sets ``exif_status = 'malformed'``.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Final, Literal

from src.domain.capture_hdr import hdr_kind
from src.domain.capture_regions import parse_regions
from src.domain.quicktime_time_rules import rule_for


logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.domain.phone_words import HdrKind

PARSER_VERSION: Final = 'capture@6'

#: The GPano tag of a 360 photo (https://exiftool.org/TagNames/XMP.html#GPano).
PROJECTION_TAG: Final = 'XMP-GPano:ProjectionType'

#: The Apple content identifier that pairs a Live Photo's still with its clip: the still's Apple
#: maker note tag 0x0011 (https://exiftool.org/TagNames/Apple.html, printed under the family 1 group
#: ``Apple``) and the clip's ``com.apple.quicktime.content.identifier`` key
#: (https://exiftool.org/TagNames/QuickTime.html, group ``Keys``).
CONTENT_IDENTIFIER_TAGS: Final[tuple[str, ...]] = (
    'Apple:ContentIdentifier',
    'Keys:ContentIdentifier',
)

#: The body serial number tags, in the order they are trusted: the EXIF tag (0xa431, which the EXIF
#: specification calls BodySerialNumber; ExifTool names it ``SerialNumber``), then the maker-note
#: body serials, then the maker notes that keep the body serial only in an internal field.
SERIAL_TAGS: Final[tuple[str, ...]] = (
    'ExifIFD:SerialNumber',
    'Canon:SerialNumber',
    'Nikon:SerialNumber',
    'Sony:SerialNumber',
    'Olympus:SerialNumber',
    'Pentax:SerialNumber',
    'Samsung:SerialNumber',
    'Sigma:SerialNumber',
    'Leica:SerialNumber',
    'Kodak:SerialNumber',
    'Ricoh:BodySerialNumber',
    'Panasonic:InternalSerialNumber',
    'FujiFilm:InternalSerialNumber',
    'Minolta:InternalSerialNumber',
)
#: The XMP tag names the front reads and the sidecar writer (``sidecar_tags``) writes: one table, so
#: a sidecar the app writes is read back under the names it was written under.
XMP_DATE_TAG: Final = 'XMP-exif:DateTimeOriginal'
XMP_DATE_CREATED_TAG: Final = 'XMP-photoshop:DateCreated'
XMP_LATITUDE_TAG: Final = 'XMP-exif:GPSLatitude'
XMP_LONGITUDE_TAG: Final = 'XMP-exif:GPSLongitude'
XMP_ALTITUDE_TAG: Final = 'XMP-exif:GPSAltitude'
XMP_ALTITUDE_REF_TAG: Final = 'XMP-exif:GPSAltitudeRef'
XMP_TITLE_TAG: Final = 'XMP-dc:Title'
XMP_DESCRIPTION_TAG: Final = 'XMP-dc:Description'
XMP_SUBJECT_TAG: Final = 'XMP-dc:Subject'
XMP_HIERARCHY_TAG: Final = 'XMP-lr:HierarchicalSubject'
XMP_CREATOR_TOOL_TAG: Final = 'XMP-xmp:CreatorTool'
XMP_IDENTIFIER_TAG: Final = 'XMP-xmp:Identifier'
#: The structured face-region tags (Metadata Working Group, Microsoft); the sidecar writer writes the first.
XMP_REGION_INFO_TAG: Final = 'XMP-mwg-rs:RegionInfo'
XMP_REGION_INFO_MP_TAG: Final = 'XMP-MP:RegionInfoMP'
#: Flattened tags the first read asks for only to learn that the file has regions.
REGION_FLAG_TAGS: Final = ('XMP-mwg-rs:RegionType', 'XMP-MP:RegionPersonDisplayName')
#: What the exporter writes in ``CreatorTool`` (the XMP Basic property for the tool that made the
#: resource) and the prefix of its ``Identifier``, which names the exporting library: the two tell a
#: sidecar OpenProcessor wrote from one another tool wrote, and its library from every other.
EXPORT_CREATOR: Final = 'OpenProcessor'
EXPORT_ORIGIN_PREFIX: Final = 'openprocessor:'
#: The tags only an export writes (plan 17 section 9): the rating, the people, the owner's template and, for a copy
#: of a photo, the Metadata Working Group keyword and caption tags and the EXIF capture time pair.
XMP_CREATOR_NAME_TAG: Final = 'XMP-dc:Creator'
EXPORT_RATING_TAG: Final = 'XMP-xmp:Rating'
EXPORT_PERSON_TAG: Final = 'XMP-iptcExt:PersonInImage'
EXPORT_RIGHTS_TAG: Final = 'XMP-dc:Rights'
EXPORT_CREDIT_TAG: Final = 'XMP-photoshop:Credit'
EXPORT_USAGE_TERMS_TAG: Final = 'XMP-xmpRights:UsageTerms'
EXPORT_COPY_KEYWORDS_TAG: Final = 'MWG:Keywords'
EXPORT_COPY_DESCRIPTION_TAG: Final = 'MWG:Description'
EXPORT_EXIF_DATE_TAG: Final = 'ExifIFD:DateTimeOriginal'
EXPORT_EXIF_OFFSET_TAG: Final = 'ExifIFD:OffsetTimeOriginal'
_TITLE_TAGS: Final = (XMP_TITLE_TAG, 'IPTC:ObjectName', 'Keys:Title')
_CAPTION_TAGS: Final = (XMP_DESCRIPTION_TAG, 'IPTC:Caption-Abstract', 'IFD0:ImageDescription')
_SOFTWARE_TAGS: Final = ('IFD0:Software', 'Keys:Software')
_FLAT_KEYWORD_TAGS: Final = (XMP_SUBJECT_TAG, 'IPTC:Keywords')
#: Video containers: dates (``Keys:CreationDate`` and ``UserData:DateTimeOriginal`` can carry an
#: offset, the integer ``QuickTime:CreateDate`` never does) and the make and model atoms.
_CONTAINER_OFFSET_DATES: Final = ('Keys:CreationDate', 'UserData:DateTimeOriginal')
_CONTAINER_DATES: Final = (*_CONTAINER_OFFSET_DATES, 'QuickTime:CreateDate')
_CONTAINER_TAGS: Final = (*_CONTAINER_DATES, 'Keys:Make', 'Keys:Model')
_MAKE_TAGS: Final = ('IFD0:Make', 'Keys:Make')
_MODEL_TAGS: Final = ('IFD0:Model', 'Keys:Model')
#: The XMP date tags of a sidecar, in the order a date is taken from.
_SIDECAR_DATES: Final = (
    XMP_DATE_TAG,
    'XMP-xmp:CreateDate',
    XMP_DATE_CREATED_TAG,
)
#: The tags the reader asks ExifTool for when it reads an XMP sidecar file on its own (the file and
#: the sidecar both print under ``XMP-*`` groups, so they are two reads). ``Composite:GPSAltitude``
#: is the signed altitude; ``Composite`` has no latitude or longitude for XMP, the XMP tags are
#: signed decimals with ``-n``.
SIDECAR_TAGS: Final[tuple[str, ...]] = (
    *_SIDECAR_DATES,
    'XMP-tiff:Make',
    'XMP-tiff:Model',
    'XMP-aux:Lens',
    'XMP-tiff:Orientation',
    XMP_CREATOR_TOOL_TAG,
    XMP_TITLE_TAG,
    XMP_DESCRIPTION_TAG,
    XMP_SUBJECT_TAG,
    XMP_HIERARCHY_TAG,
    XMP_LATITUDE_TAG,
    XMP_LONGITUDE_TAG,
    'Composite:GPSAltitude',
    XMP_IDENTIFIER_TAG,
    *REGION_FLAG_TAGS,
)

#: The tags requested from ExifTool, in the keys ``-G1`` prints them under.
EXIFTOOL_TAGS: Final[tuple[str, ...]] = (
    'ExifIFD:DateTimeOriginal',
    'ExifIFD:OffsetTimeOriginal',
    'ExifIFD:SubSecTimeOriginal',
    'ExifIFD:CreateDate',
    'ExifIFD:OffsetTimeDigitized',
    'ExifIFD:SubSecTimeDigitized',
    'IFD0:Make',
    'IFD0:Model',
    'ExifIFD:LensModel',
    'ExifIFD:FocalLength',
    'ExifIFD:FocalLengthIn35mmFormat',
    'IFD0:Orientation',
    'GPS:GPSDateStamp',
    'GPS:GPSTimeStamp',
    'GPS:GPSStatus',
    'GPS:GPSHPositioningError',
    'GPS:GPSImgDirection',
    'GPS:GPSImgDirectionRef',
    'GPS:GPSSpeed',
    'GPS:GPSSpeedRef',
    'GPS:GPSMapDatum',
    'Composite:GPSLatitude',
    'Composite:GPSLongitude',
    'Composite:GPSAltitude',
    'Composite:GPSDateTime',
    *SERIAL_TAGS,
    *_SOFTWARE_TAGS,
    *_TITLE_TAGS,
    *_CAPTION_TAGS,
    *_FLAT_KEYWORD_TAGS,
    XMP_HIERARCHY_TAG,
    *_CONTAINER_TAGS,
    *REGION_FLAG_TAGS,
    PROJECTION_TAG,
    *CONTENT_IDENTIFIER_TAGS,
)

#: Set by the reader when ExifTool reports an error for the file itself (unreadable or corrupt).
FILE_ERROR_KEY: Final = 'ExifTool:Error'

ExifStatus = Literal['ok', 'absent', 'malformed', 'unknown']
TimeSource = Literal[
    'exif_original', 'exif_digitized', 'gps_utc', 'container', 'sidecar', 'user', 'camera_clock', 'none'
]  # fmt: skip
"""``user`` is written only by the fold of a ``capture_corrected`` claim and ``camera_clock`` only by the fold of a
camera's clock (``src.domain.camera_clock``), never by the reader."""
OffsetSource = Literal[
    'exif_offset', 'gps_utc_delta', 'container_offset', 'make_table', 'track_utc_delta', 'user', 'none'
]  # fmt: skip
"""``track_utc_delta`` is written by the video track scan, ``user`` by the claim fold."""

#: The plain words the metadata report serves for each time source, one per value (the words of
#: the report page for the values it had before ``capture@2``).
TIME_SOURCE_LABELS: Final[dict[str, str]] = {
    'exif_original': 'Camera clock',
    'exif_digitized': 'Scan or import time',
    'gps_utc': 'GPS time',
    'container': 'Video file date',
    'sidecar': 'XMP sidecar file',
    'user': 'Set by you',
    'camera_clock': 'Camera clock, corrected',
    'none': 'No time found',
}
#: The plain words for each offset source, one per value.
OFFSET_SOURCE_LABELS: Final[dict[str, str]] = {
    'exif_offset': 'Written by the camera',
    'gps_utc_delta': 'Worked out from GPS time',
    'container_offset': 'Written in the video file',
    'make_table': 'Rule for the camera maker',
    'track_utc_delta': 'Worked out from the video GPS track',
    'user': 'Set by you',
    'none': 'Not recorded',
}
TimePrecision = Literal['subsecond', 'second']

_MIN_OFFSET_MIN: Final = -12 * 60
_MAX_OFFSET_MIN: Final = 14 * 60
_TEXT_MAX: Final = 128
_TITLE_MAX: Final = 256
_CAPTION_MAX: Final = 2000
_KEYWORDS_MAX: Final = 200
_SERIAL_SUFFIX: Final = 4
_SPEED_TO_MPS: Final = {'K': 1 / 3.6, 'M': 0.44704, 'N': 1852 / 3600}
_EXIF_DATETIME: Final = re.compile(r'^(\d{4}):(\d{2}):(\d{2})[ T](\d{2}):(\d{2}):(\d{2})$')
_OFFSET: Final = re.compile(r'^([+-])(\d{2}):(\d{2})$')
_GPS_DATE: Final = re.compile(r'^(\d{4}):(\d{2}):(\d{2})$')
_GPS_TIME: Final = re.compile(r'^(\d{2}):(\d{2}):(\d{2})(?:\.\d+)?$')
_SUBSEC: Final = re.compile(r'^\d{1,9}$')
_CONTAINER_DATETIME: Final = re.compile(
    r'^(\d{4}):(\d{2}):(\d{2})[ T](\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,9}))?([+-]\d{2}:\d{2})?$'
)
_GPS_DATETIME: Final = re.compile(r'^(\d{4}):(\d{2}):(\d{2}) (\d{2}):(\d{2}):(\d{2})(?:\.\d+)?Z?$')


@dataclass(frozen=True)
class CaptureLocation:
    """A valid GPS fix, signed decimal degrees (WGS 84)."""

    latitude: float
    longitude: float
    altitude_m: float | None = None
    accuracy_m: float | None = None
    heading_deg: float | None = None
    precision: Literal['exact', 'coarse'] = 'exact'
    speed_mps: float | None = None
    direction_ref: Literal['T', 'M'] | None = None
    """``'T'`` true or ``'M'`` magnetic north: what ``heading_deg`` is measured from."""
    datum: str | None = None


@dataclass(frozen=True)
class CaptureMetadata:
    """Everything capture-related read from one file; every field may be ``None``.

    ``taken_local`` is ISO 8601 without a zone (``2024-03-05T14:22:11`` or with ``.fff``), read as
    floating wall-clock time; ``taken_utc`` has the same shape and is set only when an offset is
    known.
    """

    exif_status: ExifStatus
    parser: str | None = PARSER_VERSION
    taken_local: str | None = None
    taken_utc: str | None = None
    offset_minutes: int | None = None
    time_source: TimeSource = 'none'
    offset_source: OffsetSource = 'none'
    time_precision: TimePrecision | None = None
    camera_make: str | None = None
    camera_model: str | None = None
    lens_model: str | None = None
    focal_length_mm: float | None = None
    focal_length_35mm: float | None = None
    orientation: int | None = None
    location: CaptureLocation | None = field(default=None, repr=False)
    has_location: bool = False
    """A valid GPS fix was in the file; unchanged by the location policy, which only decides
    whether ``location`` is kept."""
    camera_serial: str | None = None
    software: str | None = None
    title: str | None = None
    caption: str | None = None
    keywords_read: tuple[str, ...] = ()
    exported_edits: dict[str, Any] | None = None
    """What an OpenProcessor sidecar beside the file carried (the library it came from, the time, the
    position, the title, the caption and the keyword paths), apart from the file's own values above:
    they are a person's edits, which a library imports as claims. ``None`` for every other file."""
    face_regions: Sequence[dict[str, Any]] = ()
    """The named face regions the file (or its sidecar) carried, as it states them against the
    stored image, before the EXIF orientation (:mod:`src.domain.capture_regions`)."""
    projection: Literal['equirectangular'] | None = None
    """``equirectangular`` when the file says it is a 360 photo (Google's GPano XMP ``ProjectionType``),
    else ``None``."""
    content_identifier: str | None = None
    """Apple's ``ContentIdentifier``: a Live Photo's still and its clip carry the same one; else ``None``."""
    hdr_kind: HdrKind | None = None
    """How the file carries HDR (:mod:`src.domain.capture_hdr`); ``None`` when the read printed no tag table."""


def _projection(value: Any) -> Literal['equirectangular'] | None:
    """The one projection the viewer shows; any other value (``cylindrical``, ``cubemap``) is not served."""
    return (
        'equirectangular' if isinstance(value, str) and value.strip() == 'equirectangular' else None
    )


_READABLE_SERIAL: Final = re.compile(r'[A-Za-z0-9._-]+')


def serial_suffix(serial: str | None) -> str | None:
    """The last four characters of a camera serial, the only form that is ever served. A suffix that
    holds anything but letters, digits, dots, dashes and underscores is a serial the file stored as
    garbage bytes, so it is not served."""
    suffix = serial[-_SERIAL_SUFFIX:] if serial else None
    return suffix if suffix and _READABLE_SERIAL.fullmatch(suffix) else None


def unknown_capture() -> CaptureMetadata:
    """The capture of a file whose read failed (ExifTool outage): nothing known, and no parser
    stamp, so the capture backfill reads it again."""
    return CaptureMetadata(exif_status='unknown', parser=None)


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        return None
    try:
        out = float(value)
    except ValueError:
        return None
    return out if math.isfinite(out) else None


def _text(value: Any, limit: int = _TEXT_MAX, *, lines: bool = False) -> str | None:
    """A printable, trimmed text of at most ``limit`` characters; ``lines`` keeps line breaks
    (a caption), turning ``\\r\\n`` into ``\\n``."""
    if not isinstance(value, str | int | float) or isinstance(value, bool):
        return None
    raw = str(value).replace('\r\n', '\n') if lines else str(value)
    cleaned = ''.join(ch for ch in raw if ch.isprintable() or (lines and ch == '\n')).strip()
    return cleaned[:limit].strip() or None if lines else cleaned[:limit] or None


def _first_text(
    tags: dict[str, Any], keys: tuple[str, ...], limit: int, *, lines: bool = False
) -> str | None:
    for key in keys:
        if (text := _text(tags.get(key), limit, lines=lines)) is not None:
            return text
    return None


def _keyword_items(value: Any) -> list[Any]:
    return list(value) if isinstance(value, list) else [value]


def _keywords(tags: dict[str, Any]) -> tuple[str, ...]:
    """The flat keyword lists, then the leaf of each hierarchical keyword, without repeats
    (ignoring case), at most ``_KEYWORDS_MAX``."""
    items = [i for key in _FLAT_KEYWORD_TAGS for i in _keyword_items(tags.get(key))]
    items.extend(
        path.rsplit('|', 1)[-1]
        for path in _keyword_items(tags.get(XMP_HIERARCHY_TAG))
        if isinstance(path, str)
    )
    seen: set[str] = set()
    kept: list[str] = []
    for item in items:
        text = _text(item)
        if text is not None and text.lower() not in seen and len(kept) < _KEYWORDS_MAX:
            seen.add(text.lower())
            kept.append(text)
    return tuple(kept)


def _utc_datetime(
    year: int, month: int, day: int, hour: int, minute: int, second: int
) -> datetime | None:
    try:
        return datetime(year, month, day, hour, minute, second, tzinfo=UTC)
    except ValueError:
        return None


def local_datetime(value: Any) -> datetime | None:
    """The wall-clock time as a datetime carrying UTC only as a placeholder (floating time).

    ``None`` for what the product reads as no time: not a string, not ``YYYY:MM:DD HH:MM:SS``, or a
    date that does not exist (a camera's unset ``0000:00:00 00:00:00``). The parity harness applies
    the same rule to the reference."""
    if not isinstance(value, str):
        return None
    m = _EXIF_DATETIME.match(value.strip())
    if m is None:
        return None
    return _utc_datetime(*(int(g) for g in m.groups()))


def _offset_minutes(value: Any) -> int | None:
    if not isinstance(value, str):
        return None
    m = _OFFSET.match(value.strip())
    if m is None:
        return None
    hours, minutes = int(m.group(2)), int(m.group(3))
    if minutes > 59:
        return None
    total = hours * 60 + minutes
    total = -total if m.group(1) == '-' else total
    return total if _MIN_OFFSET_MIN <= total <= _MAX_OFFSET_MIN else None


def _subsecond(value: Any) -> str | None:
    """The digits after the decimal point, or ``None`` for anything that is not digits."""
    if isinstance(value, bool) or not isinstance(value, str | int):
        return None
    digits = str(value).strip()
    return digits if _SUBSEC.match(digits) else None


_GPS_EPOCH: Final = datetime(1980, 1, 6, tzinfo=UTC)
"""The GPS system's time zero: a GPS clock reading earlier than this was never a GPS clock."""


def _gps_clock(moment: datetime | None) -> datetime | None:
    """``moment``, unless it is before the GPS epoch (a camera that wrote ``0027:09:15``): then no clock."""
    if moment is not None and moment < _GPS_EPOCH:
        logger.warning('gps_clock_before_gps_existed year=%d', moment.year)
        return None
    return moment


def _gps_utc(tags: dict[str, Any]) -> datetime | None:
    date_m = _GPS_DATE.match(str(tags.get('GPS:GPSDateStamp', '')).strip())
    time_m = _GPS_TIME.match(str(tags.get('GPS:GPSTimeStamp', '')).strip())
    if date_m is not None and time_m is not None:
        return _gps_clock(
            _utc_datetime(*(int(g) for g in date_m.groups()), *(int(g) for g in time_m.groups()))
        )
    composite = _GPS_DATETIME.match(str(tags.get('Composite:GPSDateTime', '')).strip())
    if composite is None:
        return None
    return _gps_clock(_utc_datetime(*(int(g) for g in composite.groups())))


def _iso(moment: datetime, subsec: str | None) -> str:
    # strftime's %Y is not zero-padded on glibc: year 27 would read "27-09-15", which no ISO parser takes
    base = f'{moment.year:04d}-{moment:%m-%dT%H:%M:%S}'
    return f'{base}.{subsec[:6]}' if subsec else base


def _round_to_quarter_hour(delta: timedelta) -> int:
    quarter = 15 * 60
    return round(delta.total_seconds() / quarter) * 15


@dataclass(frozen=True)
class _Time:
    local: str | None = None
    utc: str | None = None
    offset: int | None = None
    source: TimeSource = 'none'
    offset_source: OffsetSource = 'none'
    precision: TimePrecision | None = None
    malformed: bool = False


_CLOCKS: Final[tuple[tuple[TimeSource, str, str, str], ...]] = (
    (
        'exif_original',
        'ExifIFD:DateTimeOriginal',
        'ExifIFD:OffsetTimeOriginal',
        'ExifIFD:SubSecTimeOriginal',
    ),
    (
        'exif_digitized',
        'ExifIFD:CreateDate',
        'ExifIFD:OffsetTimeDigitized',
        'ExifIFD:SubSecTimeDigitized',
    ),
)


def _shifted(moment: datetime, offset_min: int) -> datetime | None:
    """``moment`` minus the offset, or ``None`` when that falls outside years 1 to 9999."""
    try:
        return moment - timedelta(minutes=offset_min)
    except OverflowError:
        return None


def _gps_offset(moment: datetime, gps: datetime | None) -> int | None:
    """The offset the camera clock and the GPS clock imply, when it is a possible zone."""
    if gps is None:
        return None
    delta = _round_to_quarter_hour(moment - gps)
    return delta if _MIN_OFFSET_MIN <= delta <= _MAX_OFFSET_MIN else None


def _clock(
    source: TimeSource,
    moment: datetime,
    subsec: str | None,
    offset: int | None,
    offset_source: OffsetSource,
) -> _Time:
    shifted = None if offset is None else _shifted(moment, offset)
    return _Time(
        local=_iso(moment, subsec),
        utc=None if shifted is None else _iso(shifted, subsec),
        offset=offset,
        source=source,
        offset_source=offset_source,
        precision='subsecond' if subsec else 'second',
    )


def _container_date(value: Any) -> tuple[datetime, str | None, int | None] | None:
    """A video container date as (wall clock, fraction digits, explicit offset); ``None`` for an
    unset (``0000:00:00 00:00:00``) or garbled one. An offset out of range is no offset."""
    m = _CONTAINER_DATETIME.match(value.strip()) if isinstance(value, str) else None
    if m is None:
        return None
    moment = _utc_datetime(*(int(m.group(i)) for i in range(1, 7)))
    if moment is None:
        return None
    return moment, m.group(7), _offset_minutes(m.group(8))


def _parse_container_time(
    tags: dict[str, Any], gps: datetime | None, make: str | None
) -> _Time | None:
    """The date of a video container: an explicit offset tag, else the GPS clock of the same
    read, else the per-make table (the integer ``QuickTime:CreateDate`` only), else floating
    local time. A tag that is unset or garbled is skipped, never malformed."""
    found = {k: v for k in _CONTAINER_DATES if (v := _container_date(tags.get(k))) is not None}
    for key in _CONTAINER_OFFSET_DATES:
        if key in found and found[key][2] is not None:
            moment, subsec, offset = found[key]
            return _clock('container', moment, subsec, offset, 'container_offset')
    if not found:
        return None
    key, (moment, subsec, _) = next(iter(found.items()))
    delta = _gps_offset(moment, gps)
    if delta is not None:
        return _clock('container', moment, subsec, delta, 'gps_utc_delta')
    rule = rule_for(make) if key == 'QuickTime:CreateDate' else None
    if rule is not None and rule.writes_utc:
        return _Time(
            utc=_iso(moment, subsec),
            source='container',
            offset_source='make_table',
            precision='subsecond' if subsec else 'second',
        )
    return _clock('container', moment, subsec, None, 'none')


def _parse_time(tags: dict[str, Any], make: str | None) -> _Time:
    gps = _gps_utc(tags)
    for source, date_key, offset_key, subsec_key in _CLOCKS:
        if date_key not in tags:
            continue
        moment = local_datetime(tags[date_key])
        if moment is None:
            return _Time(malformed=True)
        subsec = _subsecond(tags.get(subsec_key))
        offset = _offset_minutes(tags.get(offset_key))
        if offset is not None:
            return _clock(source, moment, subsec, offset, 'exif_offset')
        delta = _gps_offset(moment, gps)
        if delta is not None:
            return _clock(source, moment, subsec, delta, 'gps_utc_delta')
        return _clock(source, moment, subsec, None, 'none')
    container = _parse_container_time(tags, gps, make)
    if container is not None:
        return container
    if gps is not None:
        # No camera clock: GPS UTC time is the capture instant; the local wall clock is unknown.
        return _Time(utc=_iso(gps, None), source='gps_utc', precision='second')
    return _Time()


def _is_fix(lat: float, lon: float) -> bool:
    """In range, and not exactly (0, 0), which is no location."""
    return -90 <= lat <= 90 and -180 <= lon <= 180 and not (lat == 0 and lon == 0)


def _speed_mps(tags: dict[str, Any]) -> float | None:
    """``GPSSpeed`` in metres per second; with ``-n`` it is in the unit ``GPSSpeedRef`` names
    (K km/h, M mph, N knots), so a speed without a known unit is none."""
    speed = _number(tags.get('GPS:GPSSpeed'))
    ref = tags.get('GPS:GPSSpeedRef')
    factor = _SPEED_TO_MPS.get(ref.strip().upper()) if isinstance(ref, str) else None
    if speed is None or speed < 0 or factor is None:
        return None
    return speed * factor


def _direction_ref(value: Any) -> Literal['T', 'M'] | None:
    ref = value.strip().upper() if isinstance(value, str) else None
    return 'T' if ref == 'T' else 'M' if ref == 'M' else None


def parse_location(tags: dict[str, Any]) -> CaptureLocation | None:
    """The fix in ``tags``, or ``None`` when the product reads no location: a fix flagged void, a
    missing or out-of-range coordinate, or exactly (0, 0). The parity harness applies the same rule
    to the reference."""
    if str(tags.get('GPS:GPSStatus', '')).strip().upper() == 'V':
        return None
    lat = _number(tags.get('Composite:GPSLatitude'))
    lon = _number(tags.get('Composite:GPSLongitude'))
    if lat is None or lon is None or not _is_fix(lat, lon):
        return None
    accuracy = _number(tags.get('GPS:GPSHPositioningError'))
    heading = _number(tags.get('GPS:GPSImgDirection'))
    return CaptureLocation(
        latitude=lat,
        longitude=lon,
        altitude_m=_number(tags.get('Composite:GPSAltitude')),
        accuracy_m=accuracy if accuracy is not None and accuracy >= 0 else None,
        heading_deg=heading if heading is not None and 0 <= heading < 360 else None,
        speed_mps=_speed_mps(tags),
        direction_ref=_direction_ref(tags.get('GPS:GPSImgDirectionRef')),
        datum=_text(tags.get('GPS:GPSMapDatum')),
    )


def _positive(value: Any) -> float | None:
    number = _number(value)
    return number if number is not None and number > 0 else None


def _orientation(value: Any) -> int | None:
    number = _number(value)
    return int(number) if number is not None and number in range(1, 9) else None


def _sidecar_time(tags: dict[str, Any]) -> _Time | None:
    """The first valid sidecar date: ``YYYY:MM:DD HH:MM:SS`` with an optional fraction and offset
    (a date without a time of day is skipped)."""
    for key in _SIDECAR_DATES:
        found = _container_date(tags.get(key))
        if found is not None:
            moment, subsec, offset = found
            return _clock(
                'sidecar', moment, subsec, offset, 'none' if offset is None else 'exif_offset'
            )
    return None


def _sidecar_location(tags: dict[str, Any]) -> CaptureLocation | None:
    lat = _number(tags.get(XMP_LATITUDE_TAG))
    lon = _number(tags.get(XMP_LONGITUDE_TAG))
    if lat is None or lon is None or not _is_fix(lat, lon):
        return None
    return CaptureLocation(
        latitude=lat, longitude=lon, altitude_m=_number(tags.get('Composite:GPSAltitude'))
    )


def _keyword_paths(tags: dict[str, Any]) -> list[str]:
    """The keyword paths of an exported sidecar: each hierarchical keyword as ``A/B/C``, then the flat
    ones that are not the leaf of such a path (ignoring case), sorted, at most ``_KEYWORDS_MAX``."""
    paths: set[str] = set()
    leaves: set[str] = set()
    for item in _keyword_items(tags.get(XMP_HIERARCHY_TAG)):
        levels = (
            [t for t in (_text(p) for p in item.split('|')) if t] if isinstance(item, str) else []
        )
        if levels:
            paths.add('/'.join(levels))
            leaves.add(levels[-1].lower())
    for key in _FLAT_KEYWORD_TAGS:
        for item in _keyword_items(tags.get(key)):
            word = _text(item)
            if word is not None and word.lower() not in leaves:
                paths.add(word)
    return sorted(paths)[:_KEYWORDS_MAX]


def _origin(value: Any) -> str | None:
    """The library an exported sidecar names in its ``Identifier``."""
    for item in _keyword_items(value):
        word = _text(item)
        if word is not None and word.startswith(EXPORT_ORIGIN_PREFIX):
            return word.removeprefix(EXPORT_ORIGIN_PREFIX) or None
    return None


def _exported_edits(wanted: dict[str, Any]) -> dict[str, Any] | None:
    """The edits an OpenProcessor sidecar carried, ``None`` when it carried none."""
    when = _sidecar_time(wanted)
    place = _sidecar_location(wanted)
    title = _first_text(wanted, (XMP_TITLE_TAG,), _TITLE_MAX)
    caption = _first_text(wanted, (XMP_DESCRIPTION_TAG,), _CAPTION_MAX, lines=True)
    keywords = _keyword_paths(wanted)
    if when is None and place is None and title is None and caption is None and not keywords:
        return None
    return {
        'origin': _origin(wanted.get(XMP_IDENTIFIER_TAG)),
        'taken_local': None if when is None else when.local,
        'offset_minutes': None if when is None else when.offset,
        'lat': None if place is None else place.latitude,
        'lon': None if place is None else place.longitude,
        'altitude_m': None if place is None else place.altitude_m,
        'title': title,
        'caption': caption,
        'keywords': keywords,
    }


def _with_sidecar(base: CaptureMetadata, sidecar_tags: dict[str, Any]) -> CaptureMetadata:
    """``base`` with what the XMP sidecar says: its value beats the embedded one, field by field;
    its date replaces the whole time (value, zone and source); a field it lacks is unchanged.

    A sidecar OpenProcessor exported (its ``CreatorTool``) is not merged: it holds a person's edits,
    which are returned in ``exported_edits`` and leave the file's own values as they are."""
    wanted = {key: sidecar_tags[key] for key in SIDECAR_TAGS if key in sidecar_tags}
    regions = parse_regions(
        sidecar_tags.get(XMP_REGION_INFO_TAG), sidecar_tags.get(XMP_REGION_INFO_MP_TAG)
    )
    if regions:
        base = replace(base, face_regions=regions)
    if _text(wanted.get(XMP_CREATOR_TOOL_TAG)) == EXPORT_CREATOR:
        return replace(base, exported_edits=_exported_edits(wanted))
    when = _sidecar_time(wanted)
    place = _sidecar_location(wanted)
    keywords = _keywords(wanted)
    fields: dict[str, Any] = {
        'camera_make': _text(wanted.get('XMP-tiff:Make')),
        'camera_model': _text(wanted.get('XMP-tiff:Model')),
        'lens_model': _text(wanted.get('XMP-aux:Lens')),
        'orientation': _orientation(wanted.get('XMP-tiff:Orientation')),
        'software': _text(wanted.get('XMP-xmp:CreatorTool')),
        'title': _first_text(wanted, _TITLE_TAGS, _TITLE_MAX),
        'caption': _first_text(wanted, _CAPTION_TAGS, _CAPTION_MAX, lines=True),
        'keywords_read': keywords or None,
    }
    updates = {key: value for key, value in fields.items() if value is not None}
    if when is not None:
        updates |= {
            'taken_local': when.local,
            'taken_utc': when.utc,
            'offset_minutes': when.offset,
            'time_source': when.source,
            'offset_source': when.offset_source,
            'time_precision': when.precision,
        }
    if place is not None:
        updates |= {'location': place, 'has_location': True}
    if not updates:
        return base
    if base.exif_status == 'absent' or (base.exif_status == 'malformed' and when is not None):
        updates['exif_status'] = 'ok'
    return replace(base, **updates)


def parse_capture(
    tags: dict[str, Any], sidecar_tags: dict[str, Any] | None = None
) -> CaptureMetadata:
    """The capture metadata in ``tags`` (ExifTool ``-json -n -G1`` output of one file), and the
    XMP sidecar's ``sidecar_tags`` (its own read) when the file has one beside it."""
    parsed = _parse_embedded(tags)
    return parsed if not sidecar_tags else _with_sidecar(parsed, sidecar_tags)


def _parse_embedded(tags: dict[str, Any]) -> CaptureMetadata:
    wanted = {key: tags[key] for key in EXIFTOOL_TAGS if key in tags}
    unreadable = FILE_ERROR_KEY in tags
    if not wanted:
        return CaptureMetadata(
            exif_status='malformed' if unreadable else 'absent', hdr_kind=hdr_kind(tags)
        )
    make = _first_text(wanted, _MAKE_TAGS, _TEXT_MAX)
    when = _parse_time(wanted, make)
    location = parse_location(wanted)
    return CaptureMetadata(
        exif_status='malformed' if when.malformed or unreadable else 'ok',
        taken_local=when.local,
        taken_utc=when.utc,
        offset_minutes=when.offset,
        time_source=when.source,
        offset_source=when.offset_source,
        time_precision=when.precision,
        camera_make=make,
        camera_model=_first_text(wanted, _MODEL_TAGS, _TEXT_MAX),
        lens_model=_text(wanted.get('ExifIFD:LensModel')),
        focal_length_mm=_positive(wanted.get('ExifIFD:FocalLength')),
        focal_length_35mm=_positive(wanted.get('ExifIFD:FocalLengthIn35mmFormat')),
        orientation=_orientation(wanted.get('IFD0:Orientation')),
        location=location,
        has_location=location is not None,
        camera_serial=_first_text(wanted, SERIAL_TAGS, _TEXT_MAX),
        software=_first_text(wanted, _SOFTWARE_TAGS, _TEXT_MAX),
        title=_first_text(wanted, _TITLE_TAGS, _TITLE_MAX),
        caption=_first_text(wanted, _CAPTION_TAGS, _CAPTION_MAX, lines=True),
        keywords_read=_keywords(wanted),
        face_regions=parse_regions(tags.get(XMP_REGION_INFO_TAG), tags.get(XMP_REGION_INFO_MP_TAG)),
        projection=_projection(tags.get(PROJECTION_TAG)),
        content_identifier=_first_text(wanted, CONTENT_IDENTIFIER_TAGS, _TEXT_MAX),
        hdr_kind=hdr_kind(tags),
    )


__all__ = [
    'EXIFTOOL_TAGS',
    'FILE_ERROR_KEY',
    'OFFSET_SOURCE_LABELS',
    'PARSER_VERSION',
    'PROJECTION_TAG',
    'SERIAL_TAGS',
    'SIDECAR_TAGS',
    'TIME_SOURCE_LABELS',
    'CaptureLocation',
    'CaptureMetadata',
    'parse_capture',
    'serial_suffix',
    'unknown_capture',
]
