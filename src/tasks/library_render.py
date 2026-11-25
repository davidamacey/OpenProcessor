"""Tasks of the library render worker: thin registrations over ``services.library.render``."""

from __future__ import annotations

from src.services.library.render import music_job, render_job, sweep
from src.tasks.runtime.register import register_job


register_job('library_music_analyse', music_job.run)
register_job('library_render', render_job.run)
register_job('library_render_sweep', sweep.run)
