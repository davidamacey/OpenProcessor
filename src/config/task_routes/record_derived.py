"""Task routes of the summaries and states derived from the record."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.record_derived.sum_compact': TaskQueues.JOBS,
    'op.record_derived.sum_drift_check': TaskQueues.JOBS,
    'op.record_derived.fold_rebuild': TaskQueues.JOBS,
    'op.record_derived.project_size_reconcile': TaskQueues.JOBS,
}
