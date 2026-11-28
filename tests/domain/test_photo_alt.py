"""The served alt text of a tile: date and place, date only, no date."""

from __future__ import annotations

import datetime as dt

from src.domain.photo_alt import photo_alt


def test_date_and_place() -> None:
    assert (
        photo_alt(dt.datetime.fromisoformat('2019-06-14T18:22'), 'Lisbon')
        == 'Photo of June 14, 2019 in Lisbon'
    )


def test_date_without_place() -> None:
    assert (
        photo_alt(dt.datetime.fromisoformat('2019-06-14T00:00'), None) == 'Photo of June 14, 2019'
    )
    assert (
        photo_alt(dt.datetime.fromisoformat('2019-06-14T00:00'), '  ') == 'Photo of June 14, 2019'
    )


def test_no_date_names_no_place() -> None:
    assert photo_alt(None, 'Lisbon') == 'Photo with no date'
