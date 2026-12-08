"""The video clip job: a thin registration over ``services.library.video.clip_job``."""

from __future__ import annotations

from src.services.library.video import clip_job
from src.tasks.runtime.register import register_job


register_job(clip_job.KIND, clip_job.run)
