"""A GPS date before GPS existed is no clock, and a year below 1000 never makes an invalid ISO string.

A Wikimedia Commons photo carried ``GPSDateStamp`` ``0027:09:15``. With no camera clock the GPS time became the
capture time, rendered ``27-09-15T07:35:24`` (the year is not padded), and the first reader of that string
raised ``Invalid isoformat string``: the ingest answered 500 and the next request on the connection 502.
The GPS system started on 1980-01-06, so an earlier GPS date is a camera that wrote nonsense; it is read as no
GPS clock (as an impossible date already is), and the render pads the year so no string can be invalid.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

import pytest

from src.domain import capture_metadata as cm


if TYPE_CHECKING:
    from typing import Any

STAMPS = {'GPS:GPSDateStamp': '0027:09:15', 'GPS:GPSTimeStamp': '07:35:24'}


def _taken(tags: dict[str, Any]) -> tuple[str | None, str | None, str]:
    capture = cm.parse_capture(tags)
    return capture.taken_local, capture.taken_utc, capture.time_source


def test_a_gps_date_before_gps_existed_is_no_clock() -> None:
    assert _taken(STAMPS) == (None, None, 'none')


def test_it_is_no_clock_in_the_composite_either() -> None:
    assert _taken({'Composite:GPSDateTime': '0027:09:15 07:35:24Z'}) == (None, None, 'none')


def test_the_camera_clock_is_kept_and_gets_no_offset_from_it() -> None:
    tags = {**STAMPS, 'ExifIFD:DateTimeOriginal': '2020:05:01 10:00:00'}
    assert _taken(tags) == ('2020-05-01T10:00:00', None, 'exif_original')


def test_a_real_gps_clock_still_is_the_capture_time() -> None:
    tags = {'GPS:GPSDateStamp': '2024:03:05', 'GPS:GPSTimeStamp': '13:22:11'}
    assert _taken(tags) == (None, '2024-03-05T13:22:11', 'gps_utc')


@pytest.mark.parametrize('year', [1, 27, 999, 1000])
def test_the_rendered_time_is_always_a_valid_iso_string(year: int) -> None:
    text = cm._iso(datetime(year, 9, 15, 7, 35, 24, tzinfo=cm.UTC), None)
    assert datetime.fromisoformat(text).year == year
