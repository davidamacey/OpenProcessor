"""``bakeoff_runs``: the row that belongs to a ``bakeoff`` job.

Functions take the caller's sync session inside its transaction and never commit. The start
service inserts the row in the job's own transaction (``start_job(with_rows=...)``); the handler
records where the results are; retention asks which bake-offs are still active.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import select, update

from src.db.models.jobs import Job
from src.db.models.training import BakeoffRun
from src.db.rowcount import rows_affected
from src.domain import job_states as js
from src.domain.storage_keys import make_key


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.orm import Session


JOB_KIND: Final = 'bakeoff'
"""The kind of the job a bake-off run belongs to (``ix_jobs_active`` holds the active jobs by kind)."""


@dataclass(frozen=True)
class ActiveBakeoff:
    job_id: uuid.UUID
    project_id: uuid.UUID
    status: str
    params: dict[str, Any]


def insert_run(
    session: Session,
    *,
    job_id: uuid.UUID,
    project_id: uuid.UUID,
    eval_dataset_keys: Sequence[str],
    models: Sequence[Any],
) -> None:
    """One row per job; ``eval_dataset_key`` joins the compared datasets' ids with commas."""
    session.add(
        BakeoffRun(
            job_id=job_id,
            project_id=project_id,
            eval_dataset_key=','.join(eval_dataset_keys),
            models=list(models),
        )
    )
    session.flush()


def set_results_key(session: Session, job_id: uuid.UUID, slug: str, run_name: str) -> bool:
    """Record where the results are (``bakeoff_results/<slug>/<run_name>``, ``run_name`` being
    the spec's directory name); false when the job has no row."""
    result = session.execute(
        update(BakeoffRun)
        .where(BakeoffRun.job_id == job_id)
        .values(results_storage_key=make_key('bakeoff_results', slug, run_name))
    )
    return bool(rows_affected(result))


def active_bakeoffs(session: Session) -> list[ActiveBakeoff]:
    """Bake-offs of every project whose job is queued, running, paused or cancelling (``ix_jobs_active``; only a
    job of kind ``bakeoff`` has a ``bakeoff_runs`` row, so the kind narrows the read and changes no answer).

    Needs a deployment-scoped transaction: the arbiter is global.
    """
    rows = session.execute(
        select(BakeoffRun.job_id, BakeoffRun.project_id, Job.status, Job.params)
        .join(Job, Job.id == BakeoffRun.job_id)
        .where(Job.kind == JOB_KIND, Job.status.in_(sorted(js.ACTIVE)))
        .order_by(Job.created_at)
    ).all()
    return [
        ActiveBakeoff(job_id, project_id, status, dict(params or {}))
        for job_id, project_id, status, params in rows
    ]
