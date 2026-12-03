"""The video captions job: a thin registration over ``services.library.video.captions_job``."""

from __future__ import annotations

from src.services.library.video import captions_job
from src.tasks.runtime.register import register_job


register_job(captions_job.KIND, captions_job.run)
