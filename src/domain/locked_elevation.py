"""When the locked folder is open: the arithmetic of one session's elevation (chapter 13, INTERFACE section 10).

Pure, with the clock passed in. Unlocking with the PIN opens the folder for ``ELEVATION`` (15 minutes) from
that moment; every read inside the folder moves the end to 15 minutes after the read, never past
``ELEVATION_MAX`` (60 minutes) after the unlock; Lock, sign-out, a password change and a PIN change end it.
A key never has an elevation. A person who wants the folder open for longer unlocks again with the PIN.
"""

from __future__ import annotations

import datetime as dt
from typing import Final

from src.domain.access import ELEVATION, ELEVATION_MAX


EXTEND_AFTER: Final = dt.timedelta(seconds=30)
"""A read moves the end only when that gains at least this much: a grid of a hundred thumbnails is one
write, not a hundred, and the folder still never closes under a person who is looking at it."""


def opened(now: dt.datetime) -> tuple[dt.datetime, dt.datetime]:
    """``(elevated_at, elevated_until)`` of a session unlocked at ``now``."""
    return now, now + ELEVATION


def is_open(elevated_until: dt.datetime | None, now: dt.datetime) -> bool:
    """Whether the folder is open at ``now``."""
    return elevated_until is not None and now < elevated_until


def extended_until(
    elevated_at: dt.datetime | None, elevated_until: dt.datetime | None, now: dt.datetime
) -> dt.datetime | None:
    """The new end after a read at ``now``, or ``None`` when nothing should be written: the folder is
    shut, the end is already within :data:`EXTEND_AFTER` of what a read would give, or the 60-minute
    ceiling is reached."""
    if elevated_at is None or not is_open(elevated_until, now):
        return None
    ceiling = elevated_at + ELEVATION_MAX
    wanted = min(now + ELEVATION, ceiling)
    if elevated_until is None or wanted - elevated_until < EXTEND_AFTER:
        return None
    return wanted


def seconds_left(elevated_until: dt.datetime | None, now: dt.datetime) -> int:
    """Whole seconds the folder stays open (0 when it is shut)."""
    if not is_open(elevated_until, now) or elevated_until is None:
        return 0
    return max(0, int((elevated_until - now).total_seconds()))
