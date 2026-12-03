"""The face tracks job: a thin registration over ``services.library.video.face_tracks``."""

from __future__ import annotations

from src.services.library.video import face_tracks
from src.tasks.runtime.register import register_job


register_job('library_video_tracks', face_tracks.run_job)
