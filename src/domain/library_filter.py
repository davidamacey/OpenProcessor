"""The library filter as the database layer reads it: the fields of the wire ``LibraryFilter``.

``src/db`` never imports ``src/schemas``, so the query builder (``src/services/library/query.py``)
turns the wire model into this frozen form once per request; the clause builders of
``src/db/queries/library_filter/`` read only this. A field left at its default constrains nothing.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, fields
from typing import Literal

from src.domain.region_text import TextMatch


Visibility = Literal['default', 'favourites', 'archived', 'hidden', 'trash', 'locked', 'unlocked']
Quality = Literal['low', 'ok']
Eyes = Literal['open', 'closed']


@dataclass(frozen=True)
class LibraryFilterSpec:
    """One library filter; each set field narrows the list (a list inside a field is one test)."""

    taken_from: str | None = None
    taken_to: str | None = None
    on_this_day: bool | None = None
    class_name: tuple[str, ...] | None = None
    place: tuple[str, ...] | None = None
    geo_bbox: tuple[float, ...] | None = None
    camera_model: tuple[str, ...] | None = None
    lens_model: tuple[str, ...] | None = None
    keyword: tuple[str, ...] | None = None
    favourite: bool | None = None
    pick: str | None = None
    album: str | None = None
    not_in_album: bool | None = None
    has_location: bool | None = None
    text: str | None = None
    smart_album: str | None = None
    person: tuple[str, ...] | None = None
    person_any: tuple[str, ...] | None = None
    visibility: Visibility = 'default'
    collapse_stacks: bool | None = None
    quality: Quality | None = None
    eyes: Eyes | None = None
    smiling: bool | None = None
    event: tuple[str, ...] | None = None
    trip: tuple[str, ...] | None = None
    folder: str | None = None
    rule: str | None = None
    size_min_bytes: int | None = None
    size_max_bytes: int | None = None
    colour: tuple[str, ...] | None = None
    media_kind: str | None = None
    plate_text: str | None = None
    plate_text_match: TextMatch | None = None
    plate_text_to_check: bool | None = None
    # a term of the metadata edits' media filter only (lane L-M2); the wire LibraryFilter has none
    serial_suffix: str | None = None


FILTER_FIELDS: frozenset[str] = frozenset(f.name for f in fields(LibraryFilterSpec))


def set_fields(f: LibraryFilterSpec) -> frozenset[str]:
    """The fields of ``f`` that differ from their default (``visibility`` included)."""
    blank = LibraryFilterSpec()
    return frozenset(name for name in FILTER_FIELDS if getattr(f, name) != getattr(blank, name))


def parse_local(value: str, *, field: str) -> tuple[dt.datetime, bool]:
    """``(the wall-clock time, True when ``value`` is a date)`` of an ISO date or a local date-time
    without a zone. Raises ``ValueError`` naming ``field`` for anything else."""
    try:
        if len(value) == 10:
            return dt.datetime.combine(dt.date.fromisoformat(value), dt.time()), True
        stamp = dt.datetime.fromisoformat(value)
    except ValueError as exc:
        msg = f'{field}: {value!r} is not an ISO date or local date-time'
        raise ValueError(msg) from exc
    if stamp.tzinfo is not None:
        msg = f'{field}: {value!r} carries a zone; library times are local, without one'
        raise ValueError(msg)
    return stamp, False


UNDATED = 'undated'
"""The key of the timeline bucket of photos with no date (stored as ``0001-01-01`` in the summary)."""
UNDATED_BUCKET = dt.date(1, 1, 1)


@dataclass(frozen=True)
class BucketRange:
    """A timeline bucket key as the days it covers: ``[start, end)``; both ``None`` for
    :data:`UNDATED`. ``granularity`` is ``year``, ``month``, ``day`` or ``undated``."""

    key: str
    start: dt.date | None
    end: dt.date | None
    granularity: str


def _next_month(day: dt.date) -> dt.date:
    return dt.date(day.year + day.month // 12, day.month % 12 + 1, 1)


def parse_bucket(key: str) -> BucketRange:
    """The range of a bucket key: ``undated``, ``YYYY``, ``YYYY-MM`` or ``YYYY-MM-DD``.
    Raises ``ValueError`` for anything else."""
    if key == UNDATED:
        return BucketRange(key, None, None, UNDATED)
    try:
        if len(key) == 4 and key.isdigit():
            start = dt.date(int(key), 1, 1)
            return BucketRange(key, start, dt.date(start.year + 1, 1, 1), 'year')
        if len(key) == 7 and key[4] == '-':
            start = dt.date(int(key[:4]), int(key[5:]), 1)
            return BucketRange(key, start, _next_month(start), 'month')
        if len(key) == 10:
            start = dt.date.fromisoformat(key)
            return BucketRange(key, start, start + dt.timedelta(days=1), 'day')
    except ValueError:
        pass
    msg = f'bucket: {key!r} is not undated, YYYY, YYYY-MM or YYYY-MM-DD'
    raise ValueError(msg)


__all__ = [
    'FILTER_FIELDS',
    'UNDATED',
    'UNDATED_BUCKET',
    'BucketRange',
    'Eyes',
    'LibraryFilterSpec',
    'Visibility',
    'parse_bucket',
    'parse_local',
    'set_fields',
]
