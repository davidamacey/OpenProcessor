"""The library statistics job: a thin registration over ``services/library/statistics``."""

from __future__ import annotations

from src.services.library import statistics
from src.tasks.runtime.register import register_job


register_job('library_statistics', statistics.run_statistics_job)
