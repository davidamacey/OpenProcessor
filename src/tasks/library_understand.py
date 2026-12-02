"""The understanding lanes' jobs: thin registrations over ``services/library``."""

from __future__ import annotations

from src.services.library import lookup
from src.tasks.runtime.register import register_job


register_job('library_lookup', lookup.run_lookup_job)
