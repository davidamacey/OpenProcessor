"""The tasks of the burned copies: thin registrations over ``services/privacy`` (plan 15 sections 4.10, 4.11)."""

from __future__ import annotations

from src.services.privacy import outbound_sweep, redact_job
from src.services.privacy.video_burn import job as video_burn_job
from src.tasks.runtime.register import register_job


register_job('privacy_redact', redact_job.run_redact_job)
register_job('outbound_sweep', outbound_sweep.run_sweep_job)
register_job('privacy_video_burn', video_burn_job.run_burn_job)
