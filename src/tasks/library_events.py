"""The library's events job: a thin registration over ``services/library/events``."""

from __future__ import annotations

from src.services.library import events
from src.tasks.runtime.register import register_job


register_job('library_events_build', events.run_events_job)
