"""The library's memories job: a thin registration over ``services/library/memories/job``."""

from __future__ import annotations

from src.services.library.memories import job
from src.tasks.runtime.register import register_job


register_job('library_memories_build', job.run_memories_job)
