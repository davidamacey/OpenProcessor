"""The memories knowledge graph's job: a thin registration over ``services/library/graph``."""

from __future__ import annotations

from src.services.library.graph import job
from src.tasks.runtime.register import register_job


register_job(job.JOB_KIND, job.run_graph_job)
