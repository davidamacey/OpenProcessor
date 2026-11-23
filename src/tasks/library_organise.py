"""Tasks of the library's organising acts: thin registrations over ``services.library`` and the erasure runner."""

from __future__ import annotations

from src.services.erasure import runner
from src.services.library import operations
from src.tasks.runtime.register import register_job


register_job('library_bulk_op', operations.run_bulk_job)
register_job('library_trash_empty', runner.run)
register_job('library_trash_expire', runner.run)
