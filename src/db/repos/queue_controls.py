"""The held queues of the deployment: one row per queue, ``paused_at`` set while it is held.

The row is the truth of a person's hold. The worker's claim (:func:`src.db.repos.jobs.claim`) and the reaper's
rules c and d read it in their own statements, next to the home GPU sequencer's hold (``held_queues`` in the
``sequencer`` section of ``deployment_settings('vlm_paused_for_training')``, :mod:`src.domain.gpu_arbiter_state`);
this module is the writer and the reader of the person's side and of the queues page, which a person's resume
changes and the sequencer's hold does not.
Functions take the caller's sync session and never commit. ``queue_controls`` has no project column and no
row-level security, so a project scope reads and writes it as the deployment scope does.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import text

from src.db.rowcount import rows_affected


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.orm import Session


@dataclass(frozen=True)
class QueueControl:
    queue: str
    paused_at: dt.datetime | None
    paused_by: str | None


def read_all(session: Session) -> dict[str, QueueControl]:
    """Every row (at most one per queue, the primary key): the queues page reads the whole table."""
    rows = session.execute(text('SELECT queue, paused_at, paused_by FROM queue_controls'))
    return {r.queue: QueueControl(r.queue, r.paused_at, r.paused_by) for r in rows}


def is_paused(session: Session, queue: str) -> bool:
    return bool(
        session.execute(
            text(
                'SELECT EXISTS (SELECT 1 FROM queue_controls '
                'WHERE queue = :queue AND paused_at IS NOT NULL)'
            ),
            {'queue': queue},
        ).scalar_one()
    )


def pause(session: Session, queue: str, by: str) -> bool:
    """Hold the queue; false when it was held already (the first person's time and name stay)."""
    # upsert kept as written: fenced by WHERE paused_at IS NULL and sets paused_at = now()
    row = session.execute(
        text(
            'INSERT INTO queue_controls (queue, paused_at, paused_by) VALUES (:queue, now(), :by) '
            'ON CONFLICT (queue) DO UPDATE SET paused_at = now(), paused_by = :by '
            'WHERE queue_controls.paused_at IS NULL RETURNING queue'
        ),
        {'queue': queue, 'by': by},
    ).first()
    return row is not None


def resume(session: Session, queue: str) -> bool:
    """Release the queue; false when it was not held."""
    row = session.execute(
        text(
            'UPDATE queue_controls SET paused_at = NULL, paused_by = NULL '
            'WHERE queue = :queue AND paused_at IS NOT NULL RETURNING queue'
        ),
        {'queue': queue},
    ).first()
    return row is not None


_RESTART_WAITS = text(
    'UPDATE jobs SET queued_at = now(), last_dispatched_at = NULL, updated_at = now() '
    "WHERE queue = :queue AND status = 'queued'"
)


def restart_waits(session: Session, queue: str) -> int:
    """Start the queue wait of its queued jobs again and forget their last dispatch.

    Rule d fails a job past its queue wait, and the time a queue was held is not the job's fault; rule c
    sends a queued job whose last dispatch is old or unset and whose marker is gone, which the held
    deliveries cleared (``ix_jobs_queued``: the queued rows by their wait).
    """
    result = session.execute(_RESTART_WAITS, {'queue': queue})
    return rows_affected(result)


_COUNTS = text(
    'SELECT kind, status, count(*) AS n FROM jobs '
    'WHERE project_id = :project AND kind = ANY(:kinds) AND status = ANY(:statuses) '
    'GROUP BY kind, status'
)


def job_counts(
    session: Session, project: uuid.UUID, kinds: Sequence[str], statuses: Sequence[str]
) -> dict[tuple[str, str], int]:
    """This project's jobs of ``kinds`` in ``statuses``, counted by ``(kind, status)`` in one statement
    (``ix_jobs_project_recent``: project, then kind)."""
    rows = session.execute(
        _COUNTS, {'project': project, 'kinds': sorted(kinds), 'statuses': sorted(statuses)}
    )
    return {(r.kind, r.status): int(r.n) for r in rows}


RUNNING_CAP = 1000
"""Most running jobs one hold reads; a queue runs as many jobs as it has workers, far fewer."""

_RUNNING = text(
    'SELECT id, project_id, kind, status FROM jobs '
    "WHERE queue = :queue AND status IN ('running', 'cancelling') ORDER BY queued_at LIMIT :cap"
)


@dataclass(frozen=True)
class RunningJob:
    id: uuid.UUID
    project_id: uuid.UUID | None
    kind: str
    status: str


def running_jobs(session: Session, queue: str) -> list[RunningJob]:
    """Jobs of the queue that run now, in every project (``ix_jobs_live``); deployment scope."""
    rows = session.execute(_RUNNING, {'queue': queue, 'cap': RUNNING_CAP})
    return [RunningJob(r.id, r.project_id, r.kind, r.status) for r in rows]
