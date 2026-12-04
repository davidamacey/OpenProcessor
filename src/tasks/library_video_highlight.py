"""The video highlight job: a thin registration over ``services.library.video.highlights``."""

from __future__ import annotations

from src.services.library.video import highlights
from src.tasks.runtime.register import register_job


register_job(highlights.KIND, highlights.run)
