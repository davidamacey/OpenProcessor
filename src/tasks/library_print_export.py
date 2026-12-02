"""Tasks of the print export: thin registrations over ``services.library.prints``."""

from __future__ import annotations

from src.services.library.prints import export_job, sweep
from src.tasks.runtime.register import register_job


register_job('library_print_export', export_job.run)
register_job('library_print_sweep', sweep.run)
