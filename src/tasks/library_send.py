"""Task of a send to a project: a thin registration over the combine's send job."""

from __future__ import annotations

from src.services.projects.combine.job import run_send_job
from src.tasks.runtime.register import register_job


register_job('library_send', run_send_job)
