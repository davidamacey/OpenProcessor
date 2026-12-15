"""The photo-caption job: a thin registration over ``services/library/captions``."""

from __future__ import annotations

from src.config.job_kinds.library_meanings import CAPTIONS_JOB_KIND
from src.services.library import captions
from src.tasks.runtime.register import register_job


register_job(CAPTIONS_JOB_KIND, captions.run_captions_job)
