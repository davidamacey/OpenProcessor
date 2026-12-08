"""The library's calendar sync job: a thin registration over ``services/library/calendar/google_sync``."""

from __future__ import annotations

from src.services.library.calendar import google_sync
from src.tasks.runtime.register import register_job


register_job('library_calendar_sync', google_sync.run_account_sync)
