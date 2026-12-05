"""A photo along a track is served with its picture, so the track page shows thumbnails."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

from src.domain.derived_keys import cache_key
from src.services.library.metadata import tracks


def test_a_photo_along_carries_the_address_of_its_thumbnail() -> None:
    image_id = uuid.uuid4()
    row: dict[str, Any] = {
        'image_id': image_id,
        'content_sha256': bytes.fromhex('ab' * 32),
        'imohash': bytes.fromhex('cd' * 16),
        'taken_utc': dt.datetime(2019, 6, 14, 9, 12, tzinfo=dt.UTC),
        'lat': 38.72,
        'lon': -9.14,
    }
    along = tracks._photo_along(row, '/curation/projects/holiday')
    assert along.thumbnail_url == (
        f'/curation/projects/holiday/images/{along.image_id}/thumbnail'
        f'?c={cache_key(row["content_sha256"], row["imohash"])}'
    )
    assert along.taken_utc == '2019-06-14T09:12:00Z'
