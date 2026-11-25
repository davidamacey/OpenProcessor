"""The library's exclusion sweep: a thin registration over ``services/library/exclusion_sweep``."""

from __future__ import annotations

from src.services.library import exclusion_sweep
from src.tasks.runtime.register import register_job


register_job('library_exclusion_sweep', exclusion_sweep.run_sweep_job)
