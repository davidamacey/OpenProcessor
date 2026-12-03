"""The task of shared people: a thin registration over ``services/sharing/people``."""

from __future__ import annotations

from src.services.sharing import people
from src.tasks.runtime.register import register_job


register_job('share_people_match', people.run_match_job)
