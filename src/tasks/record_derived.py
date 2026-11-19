"""Tasks of the summaries and states derived from the record: thin registrations over ``services``."""

from __future__ import annotations

from src.services.periodic import sum_compact
from src.tasks.runtime.register import register_job


register_job('sum_compact', sum_compact.run)
