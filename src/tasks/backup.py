"""The backup job registrations: thin over ``services/backup``."""

from __future__ import annotations

from src.services.backup import retention, runs
from src.tasks.runtime.register import register_job


register_job('backup_run', runs.run_backup_job)
register_job('backup_prune', retention.run_prune_job)
