"""Tasks of the near-duplicate service: thin registrations over ``services/near_duplicates``."""

from __future__ import annotations

from src.services.near_duplicates import jobs
from src.tasks.runtime.register import register_job


register_job('near_dup_score', jobs.score)
register_job('near_dup_group', jobs.group)
register_job('near_dup_rescore', jobs.run_rescore)
