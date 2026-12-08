"""Tasks of the print documents: thin registrations over ``services.library.prints``."""

from __future__ import annotations

from src.services.library.prints import layout_job
from src.tasks.runtime.register import register_job


register_job('library_print_layout', layout_job.run)
