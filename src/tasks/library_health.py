"""The library health job: a thin registration over ``services/library/health_report``."""

from __future__ import annotations

from src.services.library import health_report
from src.tasks.runtime.register import register_job


register_job('library_health', health_report.run_health_job)
