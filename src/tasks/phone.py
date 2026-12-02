"""The phone feed's marking job: a thin registration over ``services/phone/marks_job``."""

from __future__ import annotations

from src.services.phone import marks_job
from src.tasks.runtime.register import register_job


register_job('phone_marks_rule', marks_job.run_job)
