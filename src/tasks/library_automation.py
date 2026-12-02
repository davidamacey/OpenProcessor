"""The rule run job: a thin registration over ``services/library/automation_run``."""

from __future__ import annotations

from src.services.library import automation_run
from src.tasks.runtime.register import register_job


register_job('library_automation', automation_run.run_automation_job)
