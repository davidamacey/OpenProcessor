"""The names of ``src.domain.backup_policy`` that the revisions of this package read, as v0.7.0 shipped them, frozen.

A released revision never reads a value from live application code (Alembic, Operations.execute: "it's a recommended
practice to at least ensure the definition of a table is self-contained within the migration script"); a later release
may widen a list. The revisions use this module as they used the live one (``backup_policy.NAME``).
"""

from __future__ import annotations

from typing import Final


DEFAULT_CHECK_GROUPS: Final = 28

DEFAULT_CHECK_NEXT_GROUP: Final = 1

DEFAULT_ENABLED: Final = True

DEFAULT_EVERY_HOURS: Final = 24

DEFAULT_INCLUDE_INSTALL_FILES: Final = False

DEFAULT_INCLUDE_ORIGINALS: Final = False

DEFAULT_INCLUDE_PROMOTED_MODELS: Final = True

DEFAULT_INCLUDE_STATE_FILES: Final = True

DEFAULT_KEEP_DAILY: Final = 14

DEFAULT_KEEP_MONTHLY: Final = 12

DEFAULT_KEEP_WEEKLY: Final = 8

DEFAULT_SCHEDULE_HOUR: Final = 3

DEFAULT_TIME_ZONE: Final = 'UTC'

DEFAULT_VERIFY_EVERY_DAYS: Final = 7

EVERY_HOURS_MAX: Final = 168

EVERY_HOURS_MIN: Final = 1

KEEP_MAX: Final = 1000

KEEP_MIN: Final = 0

SCHEDULE_HOUR_MAX: Final = 23

SCHEDULE_HOUR_MIN: Final = 0

TARGET_NAME_PATTERN: Final = '^[a-z0-9][a-z0-9_-]{0,31}$'

VERIFY_EVERY_DAYS_MAX: Final = 365

VERIFY_EVERY_DAYS_MIN: Final = 1
