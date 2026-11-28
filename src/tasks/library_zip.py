"""The library zip job: a thin registration over ``services/library/zip_job``."""

from __future__ import annotations

from src.services.library import zip_job
from src.tasks.runtime.register import register_job


register_job('library_zip', zip_job.run_zip_job)
