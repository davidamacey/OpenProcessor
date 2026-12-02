"""The clean-up page's merge job: a thin registration over ``services/library/cleanup_merge``."""

from __future__ import annotations

from src.services.library import cleanup_merge
from src.tasks.runtime.register import register_job


register_job('library_cleanup_merge', cleanup_merge.run_merge_job)
