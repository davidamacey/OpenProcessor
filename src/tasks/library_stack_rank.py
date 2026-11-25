"""The library's stack ranking job: a thin registration over ``services/library/stack_ranking``."""

from __future__ import annotations

from src.services.library import stack_ranking
from src.tasks.runtime.register import register_job


register_job('library_stack_rank', stack_ranking.run_rank_job)
