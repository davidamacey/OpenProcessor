"""Job kinds of text on an object (research plate text plan 09h section 5.3, vote named as in
INTERFACE.md section 4 of chapter 5).

The three kinds (the purge of readings, ``identity_text_purge``, is started by the command line, by the
policy route when a library turns to ``off`` and by the periodic check of a library that is ``off``)
share the exclusive group ``region_text_write`` over the whole project, so no two
writers of readings run at once and the vote sweep's start while a re-read is live answers
``job_busy`` and waits for its next tick. They run on the library queue. The re-read reads the text of
stored boxes through the image engine itself (it does not queue items for the region worker), so it is
pausable and runs in slices: a long re-read does not hold the library worker, and the vote reads and
writes rows, so neither needs a card or a queue of its own.
"""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


_HOUR_S = 3600
_QUARTER_S = 15 * 60
_DAY_S = 24 * _HOUR_S

GROUP = 'region_text_write'

KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='region_text_reread',
        task_name='op.region_text.reread',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=2 * _HOUR_S,
        hard_limit_s=2 * _HOUR_S + _QUARTER_S,
        max_queue_wait_s=_DAY_S,
        exclusive_group=GROUP,
        auto_resume=True,
        pausable=True,
        slice_s=600,
    ),
    JobKind(
        name='region_text_vote',
        task_name='op.region_text.vote',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=3 * _HOUR_S,
        hard_limit_s=3 * _HOUR_S + _QUARTER_S,
        max_queue_wait_s=_DAY_S,
        exclusive_group=GROUP,
        auto_resume=True,
    ),
    JobKind(
        name='identity_text_purge',
        task_name='op.region_text.purge',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=6 * _HOUR_S,
        hard_limit_s=6 * _HOUR_S + _QUARTER_S,
        max_queue_wait_s=_DAY_S,
        exclusive_group=GROUP,
        auto_resume=True,
    ),
)
