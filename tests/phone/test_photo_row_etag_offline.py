"""``photo.v2`` serves ``content_etag`` from the extras read; no database."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

from src.db.repos import phone_sync
from src.services.phone import feed


def _tile() -> Any:
    from tests.phone.test_sync_offline import _tile

    return _tile(7)


def test_the_row_serves_the_etag_the_read_gave() -> None:
    extra = phone_sync.PhotoExtras(
        None, dt.datetime(2026, 12, 1, tzinfo=dt.UTC), uuid.UUID(int=1), '3f9a1c04d2b7', None
    )
    assert feed.photo_row(_tile(), extra).content_etag == '3f9a1c04d2b7'


def test_the_extras_statement_derives_the_etag_from_sha_else_imohash_in_the_same_read() -> None:
    sql = phone_sync.S2_EXTRAS
    assert "left(encode(coalesce(p.content_sha256, p.imohash), 'hex'), 12) AS content_etag" in sql
    assert 'JOIN photos p ON p.photo_key = s.photo_key' in sql
