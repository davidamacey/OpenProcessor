"""The library health job: a thin registration over ``services/library/health_run``."""

from __future__ import annotations

from src.services.library import health_run
from src.tasks.runtime.register import register_job


register_job('library_health', health_run.run)
