"""Task of the erasure runner: a thin registration over ``services.erasure.runner``."""

from __future__ import annotations

from src.services.erasure import runner
from src.tasks.runtime.register import register_job


register_job('library_erasure', runner.run_job)
