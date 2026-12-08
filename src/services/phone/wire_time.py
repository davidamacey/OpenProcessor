"""A moment as the phone feed writes it: a UTC instant, or ``None``."""

from __future__ import annotations

import datetime as dt

from src.domain.video_track_time import iso_utc


def instant(moment: dt.datetime | None) -> str | None:
    """``moment`` as ``2026-06-14T08:12:00Z``; a naive moment is read as UTC."""
    if moment is None:
        return None
    return iso_utc(moment if moment.tzinfo is not None else moment.replace(tzinfo=dt.UTC))


__all__ = ['instant']
