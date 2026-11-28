"""The served alt text of a tile: date, time and place, date only, no date."""

from __future__ import annotations

import datetime as dt

from src.domain.photo_alt import photo_alt


def test_date_and_place() -> None:
    assert (
        photo_alt(dt.datetime.fromisoformat('2019-06-14T18:22:05'), 'Lisbon')
        == 'Photo of June 14, 2019 at 6:22:05 PM in Lisbon'
    )


def test_two_photos_of_one_day_have_different_names() -> None:
    first = photo_alt(dt.datetime.fromisoformat('2021-05-15T10:04:09'), None)
    second = photo_alt(dt.datetime.fromisoformat('2021-05-15T10:04:41'), None)
    assert first == 'Photo of May 15, 2021 at 10:04:09 AM'
    assert first != second


def test_noon_and_just_after_midnight_read_as_twelve() -> None:
    assert photo_alt(dt.datetime.fromisoformat('2021-05-15T12:00:00'), None).endswith('12:00:00 PM')
    assert photo_alt(dt.datetime.fromisoformat('2021-05-15T00:30:00'), None).endswith('12:30:00 AM')


def test_date_without_place() -> None:
    assert (
        photo_alt(dt.datetime.fromisoformat('2019-06-14T00:00'), None) == 'Photo of June 14, 2019'
    )
    assert (
        photo_alt(dt.datetime.fromisoformat('2019-06-14T00:00'), '  ') == 'Photo of June 14, 2019'
    )
    assert (
        photo_alt(dt.datetime.fromisoformat('2019-06-14T00:00'), 'Lisbon')
        == 'Photo of June 14, 2019 in Lisbon'
    )


def test_no_date_names_no_place() -> None:
    assert photo_alt(None, 'Lisbon') == 'Photo with no date'
