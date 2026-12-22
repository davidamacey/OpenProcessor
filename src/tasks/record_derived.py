"""Tasks of the summaries and states derived from the record: thin registrations over ``services``."""

from __future__ import annotations

from src.services import project_sizes
from src.services.periodic import sum_compact
from src.services.record import rebuild
from src.tasks.runtime.register import register_job


register_job('sum_compact', sum_compact.run)
register_job('sum_drift_check', sum_compact.drift_run)
register_job('fold_rebuild', rebuild.run)
register_job('project_size_reconcile', project_sizes.run)
