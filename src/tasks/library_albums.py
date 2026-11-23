"""Tasks of the library's album jobs: a thin registration over ``services/library/album_members``."""

from __future__ import annotations

from src.services.library import album_members
from src.tasks.runtime.register import register_job


register_job('library_album_members', album_members.run_members_job)
