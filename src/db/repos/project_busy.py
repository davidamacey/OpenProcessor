"""The active jobs that make a project busy (a delete, an archive or a combine source check waits for them).

The function takes the caller's session inside a deployment transaction and never commits.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import text


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection

    from sqlalchemy.orm import Session

_ACTIVE_JOBS = text(
    'SELECT j.id, j.kind, j.started_at FROM jobs j WHERE j.status = ANY(:active) AND '
    '(j.project_id = :project OR EXISTS (SELECT 1 FROM combine_sources s '
    'WHERE s.job_id = j.id AND s.source_project_id = :project) OR EXISTS (SELECT 1 FROM '
    'combine_runs r WHERE r.job_id = j.id AND r.target_project_id = :project)) '
    'ORDER BY j.created_at, j.id'
)


def active_jobs(session: Session, project_id: uuid.UUID, active: Collection[str]) -> list[Any]:
    """``(id, kind, started_at)`` of the jobs in a status of ``active`` of the project, of a combine run
    that reads it as a source and of one that writes it as the target."""
    return list(session.execute(_ACTIVE_JOBS, {'active': sorted(active), 'project': project_id}))
