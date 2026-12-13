"""The tasks of the burned copies: thin registrations over ``services/privacy`` (plan 15 section 4.10)."""

from __future__ import annotations

from src.services.privacy import outbound_sweep, redact_job
from src.tasks.runtime.register import register_job


register_job('privacy_redact', redact_job.run_redact_job)
register_job('outbound_sweep', outbound_sweep.run_sweep_job)
