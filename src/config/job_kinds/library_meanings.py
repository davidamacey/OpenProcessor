"""The job kind of the library's meanings (chapter 5, lane L-C7b): score the photos' frame vectors against the
phrases of the meaning set and store the matches. A batch commits whole and the work list is the ledger, so
a killed or paused job resumes where it was; two builds of one library never overlap.

The photo captions a vision model writes in the background (plan 23 card F18a) are the same family of work, a model's
reading of the photos, and live here too: one run a project at a time (the exclusive group is the lease), and each run
is bounded (:data:`src.services.library.captions.RUN_MAX_PHOTOS` photos or ``RUN_MAX_SECONDS``) because the ``library``
worker has one slot, so a longer run would hold every other library job; the next hourly tick continues. Captions are
committed in small batches, so a killed or paused run starts again where the photos without a caption begin."""

from __future__ import annotations

from typing import Final

from src.config.job_kinds.kind import NIGHT_WAIT_S, JobKind
from src.config.queue import TaskQueues


CAPTIONS_JOB_KIND: Final = 'library_captions'


KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='library_meanings_build',
        task_name='op.library_meanings.run',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=2 * 60 * 60,
        hard_limit_s=2 * 60 * 60 + 300,
        max_queue_wait_s=NIGHT_WAIT_S,
        exclusive_group='library_meanings',
        auto_resume=True,
    ),
    JobKind(
        name=CAPTIONS_JOB_KIND,
        task_name='op.library_captions.run',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=15 * 60,
        hard_limit_s=15 * 60 + 300,
        max_queue_wait_s=3600,
        exclusive_group='library_captions',
        auto_resume=True,
    ),
)
