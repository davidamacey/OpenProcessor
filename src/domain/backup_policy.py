"""The fixed numbers of the backup chapter: the dump flags, the restore timings and the defaults of a target.

One copy, read by the wire models (``src/schemas/curation/backup.py``), the migration and the models of
``backup_targets`` (lane B11), the run (L-BK), the verify (L-VF) and the restore (L-RS). Spec: chapter 11's
``INTERFACE.md`` sections 3, 4 and 6.

``DUMP_FORMAT``, ``DUMP_COMPRESSION``, ``EXCLUDE_TABLE_DATA`` and ``RESTORE_JOBS`` are the first four values
the measurement lane MS11 tests (``zstd:3`` and ``gzip`` against ``none``, the table list, the ``pg_restore``
job count); a coordinator change note in ``INTERFACE.md`` section 13 may change those four and nothing else.
"""

from __future__ import annotations

import datetime as dt
from typing import Final


# --- the dump (INTERFACE section 6, "A backup run") -----------------------------------------

DUMP_FORMAT: Final = 'custom'
DUMP_COMPRESSION: Final = 'none'
EXCLUDE_TABLE_DATA: Final[tuple[str, ...]] = ('events',)
RESTORE_JOBS: Final = 4
"""``pg_restore -j``."""

# --- verify and restore timings (INTERFACE section 6, "Verify" and "Restore") ---------------

VERIFY_SAMPLE: Final = 200
"""Uploaded originals restored to scratch and hashed by a verify (all of them below this)."""
DRAIN_S: Final = 35
"""Seconds the swap waits for requests in flight (the front's grace)."""
QUIESCE_S: Final = 600
"""Seconds the swap waits for running jobs outside the backup group to stop."""
EXECUTOR_STALL_S: Final = 300
"""Seconds without a journal move before ``backup_maintenance`` sends the executor again."""
SPACE_FACTOR: Final = 1.5
"""The restore needs the manifest's database size times this, plus the critical share, free."""

# --- the ``backup_targets`` defaults and checks (INTERFACE section 3) -----------------------

TARGET_NAME_PATTERN: Final = r'^[a-z0-9][a-z0-9_-]{0,31}$'
DEFAULT_ENABLED: Final = True
DEFAULT_TIME_ZONE: Final = 'UTC'
DEFAULT_SCHEDULE_HOUR: Final = 3
DEFAULT_EVERY_HOURS: Final = 24
DEFAULT_KEEP_DAILY: Final = 14
DEFAULT_KEEP_WEEKLY: Final = 8
DEFAULT_KEEP_MONTHLY: Final = 12
DEFAULT_INCLUDE_ORIGINALS: Final = False
DEFAULT_INCLUDE_STATE_FILES: Final = True
DEFAULT_INCLUDE_PROMOTED_MODELS: Final = True
DEFAULT_INCLUDE_INSTALL_FILES: Final = False
DEFAULT_INCLUDE_SOURCES: Final[tuple[str, ...]] = ()
DEFAULT_VERIFY_EVERY_DAYS: Final = 7
DEFAULT_CHECK_NEXT_GROUP: Final = 1
DEFAULT_CHECK_GROUPS: Final = 28
"""The rotating ``restic check --read-data-subset=<n>/<t>``: all data is read once every this many runs."""

SCHEDULE_HOUR_MIN: Final = 0
SCHEDULE_HOUR_MAX: Final = 23
EVERY_HOURS_MIN: Final = 1
EVERY_HOURS_MAX: Final = 168
KEEP_MIN: Final = 0
KEEP_MAX: Final = 1000
VERIFY_EVERY_DAYS_MIN: Final = 1
VERIFY_EVERY_DAYS_MAX: Final = 365


def restore_check_is_due(
    verify_every_days: int, verified_at: dt.datetime | None, now: dt.datetime
) -> bool:
    """A restore test is due every ``verify_every_days``: the newest verified run is older, or none exists."""
    return verified_at is None or now - verified_at >= dt.timedelta(days=verify_every_days)
