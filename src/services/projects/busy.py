"""Is this project busy: one query on the project's active ``jobs`` rows (02b section 2).

A project is busy while a job of its own is ``queued``, ``running``, ``paused`` or
``cancelling`` (``job_states.ACTIVE``), or while a combine run that reads it as a source is, or a run
that copies into it: a library send is a job of the library's scope whose run names the target. There is
no scan of job state files: every job kind has a row in ``jobs`` (D-75), which is the one inventory
that delete, archive and the combine source check consume (``lifecycle_checks.running_jobs``
adapts :class:`JobRef` into the wire-shaped one).

The detection worker is a stream worker, not a job: its in-flight batch is read from the worker's
own per-project liveness file and still counts, so a delete waits for the last batch to drain.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy.orm import Session

from src.config.job_kinds import KINDS
from src.config.project_context import ProjectHasNoIdError
from src.db.engine import get_poll_engine
from src.db.repos import project_busy
from src.db.session import sync_deployment_tx
from src.domain import job_states


if TYPE_CHECKING:
    from pathlib import Path

    from src.config.projects import ProjectRecord


@dataclass(frozen=True)
class JobRef:
    """One busy job, named well enough for a delete/archive busy-check
    error message ("cars has 2 running jobs: train:20260101_x,
    bakeoff:20260102_y")."""

    kind: str
    job_id: str
    # A real ISO timestamp when the job has started, else None -- never an always-empty filler.
    started_at: str | None = None
    # A human-readable label when the job source records one, else None.
    # ``lifecycle_checks.running_jobs`` falls back to ``job_id`` ONLY when this is None/empty.
    label: str | None = None


def _active_job_rows(record: ProjectRecord) -> list[JobRef]:
    """The project's active jobs, including combine runs that read it as a source or write it as the target."""
    if record.id is None:
        raise ProjectHasNoIdError(f"project '{record.slug}' has no database id")
    with Session(get_poll_engine()) as session, sync_deployment_tx(session, 'project busy check'):
        found = project_busy.active_jobs(session, record.id, job_states.ACTIVE)
        return [
            JobRef(
                kind=row.kind,
                job_id=str(row.id),
                started_at=None if row.started_at is None else row.started_at.isoformat(),
            )
            for row in found
        ]


def _unreadable_is_stale(path: Path, max_age_s: float) -> bool:
    try:
        return time.time() - path.stat().st_mtime > max_age_s
    except OSError:
        return False


def _detection_worker_inflight(record: ProjectRecord) -> list[JobRef]:
    """The detection worker's per-project ``inflight`` count.

    ``scripts/curation/worker/fairness.py``'s ``write_liveness`` drops one
    ``runtime_detection_worker_<host>.json`` file per host under this
    project's own ``project_state_dir`` every cycle (§5.1) -- a real,
    file-based liveness doc (see that module's docstring). One busy entry per host actually
    mid-batch (``inflight > 0``), keyed by hostname so a delete/archive busy-check
    error message can name which host is still working the project.

    A file whose ``updated_at`` is older than the worker heartbeat window
    (``worker_liveness.DEFAULT_MAX_AGE_S``, the same max age the worker
    healthchecks use) belongs to a worker that died mid-batch: it is not
    busy, or the project could never be deleted. A file with no numeric
    ``updated_at`` (``write_liveness`` always stamps one) counts as stale. A file that cannot be
    read or parsed counts as busy: the check refuses rather than reads the project as idle.
    """
    import json

    from src.services.curation.worker_liveness import DEFAULT_MAX_AGE_S

    state_dir = record.resources.project_state_dir
    if not state_dir.is_dir():
        return []
    out: list[JobRef] = []
    for liveness_file in sorted(state_dir.glob('runtime_detection_worker_*.json')):
        try:
            payload = json.loads(liveness_file.read_text(encoding='utf-8'))
            inflight = int(payload.get('inflight') or 0)
        except FileNotFoundError:
            continue  # the worker removed its heartbeat between the listing and the read
        except (OSError, ValueError, TypeError, AttributeError, OverflowError):
            # A heartbeat that cannot be read may be a worker mid-batch: busy, never idle, unless
            # the file itself has not been written for longer than a heartbeat window.
            if _unreadable_is_stale(liveness_file, DEFAULT_MAX_AGE_S):
                continue
            out.append(JobRef(kind='detection_worker', job_id=liveness_file.stem))
            continue
        if inflight <= 0:
            continue
        updated_at = payload.get('updated_at')
        if not isinstance(updated_at, int | float) or (
            time.time() - updated_at > DEFAULT_MAX_AGE_S
        ):
            continue
        host = str(payload.get('host') or liveness_file.stem)
        # started_at stays None: this is a liveness heartbeat
        # (updated_at), never a job start time.
        out.append(JobRef(kind='detection_worker', job_id=host))
    return out


def running_jobs(record: ProjectRecord) -> list[JobRef]:
    """Every busy job for ``record``'s project: its active ``jobs`` rows, and the detection
    worker's in-flight batch."""
    return [*_active_job_rows(record), *_detection_worker_inflight(record)]


def blocking_jobs(record: ProjectRecord) -> list[JobRef]:
    """The busy jobs that block an archive, a delete or a combine source: ``running_jobs`` without
    the maintenance kinds (a summary compaction rewrites tallies, not items, classes or boxes)."""
    return [
        j
        for j in running_jobs(record)
        if not ((kind := KINDS.get(j.kind)) is not None and kind.maintenance)
    ]


__all__ = ['JobRef', 'blocking_jobs', 'running_jobs']
