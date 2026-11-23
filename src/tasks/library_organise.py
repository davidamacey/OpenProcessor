"""Tasks of the library's organising acts: thin registrations over ``services.library``."""

from __future__ import annotations

from src.services.library import operations
from src.tasks.runtime.register import register_job


register_job('library_bulk_op', operations.run_bulk_job)
