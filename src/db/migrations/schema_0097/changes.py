"""The frozen statements of revision 0097 (the revision file only calls :mod:`apply`).

Two statements of the application read their table in full because no index held the rows they name.

``ix_api_keys_user_live``: ending every live key of a person (``accounts.revoke_user_keys``, on disabling, scheduling the
deletion of and erasing a person) filters ``user_key`` and ``revoked_at IS NULL`` with no kind, because a person's job
keys carry the person's ``user_key`` too and end with them. ``ix_api_keys_user_created`` holds only ``kind = 'person'``,
so that statement planned a sequential scan. The new partial index holds the live keys of every kind by person; a
service key has no ``user_key`` and is not in it. ``revoked_at IS NULL`` is a null test, which is leakproof, so the
forced row-level policy does not keep the index out of the plan.

``ix_jobs_active``: the bake-offs still active (``bakeoff.active_bakeoffs``) are the jobs of kind ``bakeoff`` whose status
is queued, running, paused or cancelling (``src/domain/job_states.py`` ``ACTIVE``). ``ix_jobs_live`` holds running and
cancelling only and ``ix_jobs_open`` holds queued, running, paused and interrupted, so no index held that set. The
partial index is by kind and holds only the rows of the four statuses, a small share of ``jobs``.

Both indexes are built without blocking writes (:mod:`src.db.migrations.concurrent`).
"""

from __future__ import annotations

from typing import Final


KEYS_INDEX: Final = 'ix_api_keys_user_live'
KEYS_SQL: Final = (
    f'CREATE INDEX CONCURRENTLY {KEYS_INDEX} ON api_keys (user_key) WHERE revoked_at IS NULL'
)
JOBS_INDEX: Final = 'ix_jobs_active'
JOBS_SQL: Final = (
    f'CREATE INDEX CONCURRENTLY {JOBS_INDEX} ON jobs (kind) '
    "WHERE status IN ('cancelling', 'paused', 'queued', 'running')"
)
