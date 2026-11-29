"""The places-of-interest install job: a thin registration over ``services/library/points_job``."""

from __future__ import annotations

from src.services.library import points_job
from src.tasks.runtime.register import register_job


register_job('library_points', points_job.run_points_job)
