"""The clock of a camera body: the seconds its photos' times are off (plan 17 section 8).

A body is named by its key: the serial when the file has one, else the make and model (:func:`camera_key_of`). The
database stores the digest of that key in a generated column (:data:`DIGEST_COLUMN`, made by :data:`DIGEST_SQL`) and indexes
it (``ix_photo_capture_camera_digest``), and the wire names a
body by that digest (:func:`camera_id_of`), so a serial never leaves the database. A clock is a list of segments of
a body: each moves the photos whose raw capture time lies in ``[raw_from, raw_to)`` (an open end is no bound) by its
offset. The fold (:mod:`src.domain.fold_photo`) applies the one segment a photo's raw time falls in; a person's own
time for that photo wins over it. Nothing here reads the database or a file.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import itertools
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


KEY_SQL: Final = (
    "CASE WHEN camera_serial IS NOT NULL THEN 'serial:' || camera_serial "
    "WHEN camera_model IS NOT NULL THEN 'model:' || coalesce(camera_make, '') || '|' || camera_model END"
)
"""The key of a photo's body over the columns of ``photo_capture``; ``NULL`` for a photo of no known body. The
capture reader stores no empty text, so a serial or model that is not ``NULL`` is a name."""
DIGEST_SQL: Final = f'md5({KEY_SQL})'
"""What the generated column ``photo_capture.camera_digest`` computes: the digest of the key."""
DIGEST_COLUMN: Final = 'camera_digest'
"""The stored digest. A statement compares this column, never the expression: the expression's functions are not
leakproof, so under row-level security the application role could not use the index for it."""
PRESENT_SQL: Final = f'{DIGEST_COLUMN} IS NOT NULL'
"""The predicate of the partial index: a photo with a body. A statement that reads the index repeats it."""

CAMERA_CLOCK_TIME_SOURCE: Final = 'camera_clock'
"""``photo_state.time_source`` of a time a camera clock moved (a person's own time is ``user``)."""
MAX_OFFSET_SECONDS: Final = 366 * 24 * 60 * 60
"""A clock is never off by more than a year and a day."""
MAX_SEGMENTS: Final = 20
"""The time ranges one body may have."""
UNKNOWN_CAMERA: Final = 'Unknown camera'
_SEGMENT_WORDS: Final = {
    'offset_range': 'A clock offset is never zero and never more than a year and a day.',
    'range_order': 'A time range must end after it starts.',
    'overlap': 'Two time ranges of one camera overlap.',
    'too_many': f'A camera has at most {MAX_SEGMENTS} time ranges.',
}
_EARLIEST: Final = dt.datetime.min.replace(tzinfo=dt.UTC).replace(tzinfo=None)
_MINUTE: Final = 60
_HOUR: Final = 60 * _MINUTE
_DAY: Final = 24 * _HOUR


class SegmentsError(ValueError):
    """The segments of a body break a bound; ``code`` is one of the keys of the served sentences."""

    def __init__(self, code: str) -> None:
        super().__init__(_SEGMENT_WORDS[code])
        self.code = code


@dataclass(frozen=True)
class Segment:
    """The photos whose raw capture time is in ``[raw_from, raw_to)`` are ``offset_seconds`` off (no bound: all)."""

    raw_from: dt.datetime | None
    raw_to: dt.datetime | None
    offset_seconds: int

    def holds(self, raw: dt.datetime) -> bool:
        return (self.raw_from is None or self.raw_from <= raw) and (
            self.raw_to is None or raw < self.raw_to
        )

    def as_json(self) -> dict[str, Any]:
        """The form an operation keeps (the undo puts it back)."""
        return {
            'raw_from': None if self.raw_from is None else self.raw_from.isoformat(),
            'raw_to': None if self.raw_to is None else self.raw_to.isoformat(),
            'offset_seconds': self.offset_seconds,
        }

    @classmethod
    def from_json(cls, stored: Mapping[str, Any]) -> Segment:
        start, end = stored['raw_from'], stored['raw_to']
        return cls(
            None if start is None else dt.datetime.fromisoformat(start),
            None if end is None else dt.datetime.fromisoformat(end),
            int(stored['offset_seconds']),
        )


def camera_key_of(serial: str | None, make: str | None, model: str | None) -> str | None:
    """The key of a body: ``serial:<serial>``, else ``model:<make>|<model>``; ``None`` for a photo that names neither."""
    if serial:
        return f'serial:{serial}'
    if model:
        return f'model:{make or ""}|{model}'
    return None


def digest_of(key: str) -> str:
    """The digest the database indexes: MD5 of the key's UTF-8 bytes, as ``md5(text)`` computes it (a name, not a
    secret)."""
    return hashlib.md5(key.encode(), usedforsecurity=False).hexdigest()


def camera_id_of(key: str) -> uuid.UUID:
    """The id a body goes by on the wire: its digest read as a UUID. It carries no serial and names the body's range
    of the digest index directly."""
    return uuid.UUID(hex=digest_of(key))


def label_of(make: str | None, model: str | None) -> str:
    """The name of a body as a person reads it: the model with its make before it, unless the model says it."""
    if not model:
        return make or UNKNOWN_CAMERA
    if not make or model.lower().startswith(make.lower()):
        return model
    return f'{make} {model}'


def body_name(label: str, serial_suffix: str | None) -> str:
    """The label with the last characters of the serial, when the body has one."""
    return label if serial_suffix is None else f'{label} (serial ending {serial_suffix})'


def check_segments(segments: Sequence[Segment]) -> None:
    """Refuse a set of segments that breaks a bound.

    Raises:
        SegmentsError: ``too_many``, ``offset_range``, ``range_order`` or ``overlap``.
    """
    if len(segments) > MAX_SEGMENTS:
        raise SegmentsError('too_many')
    for s in segments:
        if s.offset_seconds == 0 or abs(s.offset_seconds) > MAX_OFFSET_SECONDS:
            raise SegmentsError('offset_range')
        if s.raw_from is not None and s.raw_to is not None and s.raw_from >= s.raw_to:
            raise SegmentsError('range_order')
    ordered = sorted(segments, key=lambda s: (s.raw_from is not None, s.raw_from or _EARLIEST))
    for before, after in itertools.pairwise(ordered):
        if after.raw_from is None or before.raw_to is None or before.raw_to > after.raw_from:
            raise SegmentsError('overlap')


def offset_for(segments: Sequence[Segment], raw: dt.datetime | None) -> dt.timedelta | None:
    """The offset of the segment the raw capture time falls in; ``None`` for a photo with no time or in no segment."""
    if raw is None:
        return None
    for s in segments:
        if s.holds(raw):
            return dt.timedelta(seconds=s.offset_seconds)
    return None


def suggested_offset_seconds(reference: dt.datetime, other: dt.datetime) -> int:
    """The offset that makes ``other``'s clock say what the reference photo's clock said at the same moment."""
    return round((reference - other).total_seconds())


def offset_words(seconds: int) -> str:
    """An offset in days, hours, minutes and seconds: ``3 min 12 s later``."""
    if seconds == 0:
        return 'unchanged'
    days, rest = divmod(abs(seconds), _DAY)
    hours, rest = divmod(rest, _HOUR)
    minutes, secs = divmod(rest, _MINUTE)
    parts = [
        f'{value} {unit}'
        for value, unit in ((days, 'd'), (hours, 'h'), (minutes, 'min'), (secs, 's'))
        if value
    ]
    return f'{" ".join(parts)} {"later" if seconds > 0 else "earlier"}'


def _stamp(value: dt.datetime) -> str:
    return value.strftime('%Y-%m-%d %H:%M')


def segment_words(segment: Segment) -> str:
    """Which photos a segment moves and by how much."""
    moved = offset_words(segment.offset_seconds)
    start, end = segment.raw_from, segment.raw_to
    if start is not None and end is not None:
        return f'Photos taken from {_stamp(start)} until {_stamp(end)}, {moved}'
    if start is not None:
        return f'Photos taken from {_stamp(start)}, {moved}'
    if end is not None:
        return f'Photos taken before {_stamp(end)}, {moved}'
    return f'All photos, {moved}'


def _photos(n: int) -> str:
    return f'{n:,} photo' if n == 1 else f'{n:,} photos'


def reach_words(n_photos: int, own_time: int) -> str:
    """How many photos a clock reaches, and how many keep a time a person set for them."""
    if own_time == 0:
        return f'{_photos(n_photos)} of this camera.'
    kept = f'{own_time:,} keeps' if own_time == 1 else f'{own_time:,} keep'
    return f'{_photos(n_photos)} of this camera; {kept} a time you set yourself and {"does" if own_time == 1 else "do"} not move.'
