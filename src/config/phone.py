"""The phone app's settings (chapter 16 INTERFACE section 12), read when used so a test can set them.

The feed's two are here; the devices, upload and connect lanes append theirs.
"""

from __future__ import annotations

from typing import Final

from src.config.env import env_int


SYNC_PAGE_ENV: Final = 'OP_PHONE_SYNC_PAGE'
SYNC_PAGE_DEFAULT: Final = 1_000
TOMBSTONE_DAYS_ENV: Final = 'OP_PHONE_TOMBSTONE_DAYS'
TOMBSTONE_DAYS_DEFAULT: Final = 60


def sync_page() -> int:
    """Marks of one kind in a page of the feed (one short transaction each)."""
    return env_int(SYNC_PAGE_ENV, SYNC_PAGE_DEFAULT, minimum=1, maximum=10_000)


def tombstone_days() -> int:
    """Days a device may stay away before the prune may take the tombstones it has not read."""
    return env_int(TOMBSTONE_DAYS_ENV, TOMBSTONE_DAYS_DEFAULT, minimum=1, maximum=3_650)


__all__ = ['SYNC_PAGE_ENV', 'TOMBSTONE_DAYS_ENV', 'sync_page', 'tombstone_days']
