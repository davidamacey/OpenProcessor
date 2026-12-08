"""The library's meanings job: a thin registration over ``services/library/meanings/build``."""

from __future__ import annotations

from src.services.library.meanings import build
from src.tasks.runtime.register import register_job


register_job('library_meanings_build', build.run_meanings_job)
