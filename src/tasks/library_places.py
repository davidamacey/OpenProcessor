"""The library's place job: a thin registration over ``services/library/places``."""

from __future__ import annotations

from src.services.library import places
from src.tasks.runtime.register import register_job


register_job('library_places', places.run_places_job)
