"""The re-read and the vote of text on an object: thin registrations over
``services/curation/region_text_reread`` and ``region_text_vote``."""

from __future__ import annotations

from src.services.curation import region_text_reread, region_text_vote
from src.tasks.runtime.register import register_job


register_job('region_text_reread', region_text_reread.run_reread_job)
register_job('region_text_vote', region_text_vote.run_vote_job)
