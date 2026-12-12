"""The prompt job over a video's kept stills: a thin registration over ``services.library.video.prompts_job``."""

from __future__ import annotations

from src.services.library.video import prompts_job
from src.tasks.runtime.register import register_job


register_job('library_video_open_vocab', prompts_job.run_job)
"""The job kind that runs the active prompt set on the kept stills of one analysed video (plan 13, card VC8)."""
