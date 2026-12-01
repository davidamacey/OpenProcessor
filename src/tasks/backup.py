"""The backup job registrations: thin over ``services/backup``."""

from __future__ import annotations

from src.services.backup import restore, retention, runs, verify
from src.tasks.runtime.register import register_job


register_job('backup_run', runs.run_backup_job)
register_job('backup_prune', retention.run_prune_job)
register_job('backup_verify', verify.run_verify_job)
register_job('backup_restore', restore.run_restore_job)
