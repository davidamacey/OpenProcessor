"""The re-read, the vote and the purge of text on an object: thin registrations over
``services/curation/region_text_reread``, ``region_text_vote`` and ``identity_text_purge``."""

from __future__ import annotations

from src.services.curation import identity_text_purge, region_text_reread, region_text_vote
from src.tasks.runtime.register import register_job


register_job('region_text_reread', region_text_reread.run_reread_job)
register_job('region_text_vote', region_text_vote.run_vote_job)
register_job('identity_text_purge', identity_text_purge.run_purge_job)
