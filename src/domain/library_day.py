"""The library's day: what "today" and "this hour" are for the person, not for the server.

A library has one time zone (the setting ``time_zone``, an IANA name; none means UTC). Every place of the
library that needs today's date, or the hour of the day, takes it from here and never from the clock's own
date, so the memory of "this day in earlier years" turns over at the person's midnight
(Python ``zoneinfo``: https://docs.python.org/3/library/zoneinfo.html; aware datetimes and ``fold``:
https://docs.python.org/3/library/datetime.html#aware-and-naive-objects). ``astimezone`` applies the zone's
rules, so the hour a clock goes forward or back gives a valid local time.

Pure: no database, no network.
"""

from __future__ import annotations

import datetime as dt
from functools import lru_cache
from zoneinfo import ZoneInfo, available_timezones


UTC_NAME = 'UTC'


class UnknownZoneError(ValueError):
    """A name that is not an IANA zone the system or the pinned ``tzdata`` package knows."""


@lru_cache(maxsize=1)
def zone_names() -> tuple[str, ...]:
    """The sorted names a library may set: every zone ``zoneinfo`` can load."""
    return tuple(sorted(available_timezones()))


@lru_cache(maxsize=512)
def _zone(name: str) -> ZoneInfo:
    if name not in zone_names():
        msg = f'{name!r} is not a time zone name this build knows'
        raise UnknownZoneError(msg)
    return ZoneInfo(name)


def zone(name: str | None) -> ZoneInfo:
    """The zone ``name`` (UTC for ``None``).

    Raises:
        UnknownZoneError: ``name`` is not a name of :func:`zone_names`.
    """
    return _zone(UTC_NAME if name is None else name)


def _local(now_utc: dt.datetime, zone_name: str | None) -> dt.datetime:
    if now_utc.tzinfo is None:
        msg = 'the instant must be timezone-aware'
        raise ValueError(msg)
    return now_utc.astimezone(zone(zone_name))


def local_day(now_utc: dt.datetime, zone_name: str | None) -> dt.date:
    """The calendar date at ``now_utc`` in the library's zone: the only way the library gets "today"."""
    return _local(now_utc, zone_name).date()


def local_midnight(day: dt.date, zone_name: str | None) -> dt.datetime:
    """The instant ``day`` starts in the library's zone (an aware datetime): where "since the start of
    today" begins."""
    return dt.datetime.combine(day, dt.time.min, tzinfo=zone(zone_name))


def local_hour(now_utc: dt.datetime, zone_name: str | None) -> int:
    """The hour of the day (0 to 23) at ``now_utc`` in the library's zone."""
    return _local(now_utc, zone_name).hour
