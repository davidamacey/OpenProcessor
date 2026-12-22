"""The ``jobs`` and ``job_attempts`` tables: start, claim, fence, finish, cancel, pause, resume.

Every function takes the caller's sync ``Session`` inside the caller's scoped transaction and
never commits; an async caller wraps one in ``AsyncSession.run_sync``. This is the only module
that writes ``jobs`` (``tests/test_jobs_single_entry.py``). The statements follow
``docs/design/v070_rebuild/02b_jobs_locking_events.md`` sections 1 to 4; the state machine itself
is ``src/domain/job_states.py`` and the database trigger built from it.

Fencing: a running job's ``fencing_token`` moves up by one at every claim, and every write the
holder makes (heartbeat, progress, checkpoint, the terminal write) names that token and the
live statuses in its ``WHERE``. A holder whose lease was taken over matches no row and gets
``None`` back (``Lost`` to the caller). ``retry_count`` grows only when an attempt ends
``interrupted``, ``lost`` or ``time_limit``; a pause, resume or yield never spends an attempt.

PostgreSQL references: the locking clause (https://www.postgresql.org/docs/current/sql-select.html#SQL-FOR-UPDATE-SHARE)
and READ COMMITTED (https://www.postgresql.org/docs/current/transaction-iso.html#XACT-READ-COMMITTED):
an ``UPDATE`` that finds its row changed by a concurrent commit re-evaluates its ``WHERE`` on the
new version, which is what makes a single-statement claim a safe compare-and-set.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any

from sqlalchemy import func, insert, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError

from src.db.models.accounts import User
from src.db.models.jobs import Job
from src.domain import job_states as js
from src.domain.queue_words import EXEMPT_KINDS


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping

    from sqlalchemy.engine import RowMapping
    from sqlalchemy.orm import Session
    from sqlalchemy.sql.elements import TextClause

UQ_ACTIVE = 'uq_jobs_one_active'
UQ_IDEMPOTENCY = 'uq_jobs_idempotency'
# Outcomes that spend an attempt of the retry budget (02b section 1).
RETRY_OUTCOMES = frozenset({'interrupted', 'lost', 'time_limit'})
FINISH_STATUSES = frozenset({js.COMPLETED, js.COMPLETED_WITH_ERRORS, js.FAILED, js.CANCELLED})


class JobRepoError(Exception):
    """Base of the refusals this module raises; the service maps them to wire codes."""


class JobBusyError(JobRepoError):
    """Another job of the same exclusive group and scope is active (``uq_jobs_one_active``)."""

    def __init__(self, active_job_id: uuid.UUID | None) -> None:
        super().__init__(f'another job of this group is active: {active_job_id}')
        self.active_job_id = active_job_id


@dataclass(frozen=True)
class JobRow:
    """One ``jobs`` row as stored."""

    id: uuid.UUID
    project_id: uuid.UUID | None
    kind: str
    scope: str
    exclusive_group: str | None
    queue: str
    status: str
    params: Any
    checkpoint: Any | None
    progress: Any
    progress_updated_at: dt.datetime | None
    result: Any | None
    error_code: str | None
    error_message: str | None
    attempt: int
    retry_count: int
    max_attempts: int
    auto_resume: bool
    fencing_token: int
    owner: str | None
    heartbeat_at: dt.datetime | None
    lease_expires_at: dt.datetime | None
    max_queue_wait: dt.timedelta
    dispatch_count: int
    last_dispatched_at: dt.datetime | None
    cancel_requested_at: dt.datetime | None
    cancel_requested_by: str | None
    pause_requested_at: dt.datetime | None
    pause_reason: str | None
    idempotency_key: str | None
    parent_job_id: uuid.UUID | None
    requested_by: str
    requested_by_user_key: int | None
    created_at: dt.datetime
    queued_at: dt.datetime | None
    started_at: dt.datetime | None
    finished_at: dt.datetime | None
    updated_at: dt.datetime


_ROW_COLUMNS = [Job.__table__.c[f.name] for f in fields(JobRow)]


def _to_row(mapping: RowMapping) -> JobRow:
    return JobRow(**{f.name: mapping[f.name] for f in fields(JobRow)})


@dataclass(frozen=True)
class NewJob:
    """What the start path decides; the database assigns the id and the clocks."""

    kind: str
    project_id: uuid.UUID | None
    queue: str
    max_queue_wait: dt.timedelta
    requested_by: str
    scope: str = ''
    exclusive_group: str | None = None
    params: Mapping[str, Any] = field(default_factory=dict)
    auto_resume: bool = False
    max_attempts: int = 3
    idempotency_key: str | None = None
    parent_job_id: uuid.UUID | None = None


@dataclass(frozen=True)
class Inserted:
    """``created`` is false when an earlier row with the same idempotency key answered."""

    job: JobRow
    created: bool


def get(session: Session, job_id: uuid.UUID, project_id: uuid.UUID | None = None) -> JobRow | None:
    """The job by id; with ``project_id`` only when it is that project's (a request names it: row-level
    security is the second guard, not the only one)."""
    query = select(*_ROW_COLUMNS).where(Job.id == job_id)
    if project_id is not None:
        query = query.where(Job.project_id == project_id)
    row = session.execute(query).mappings().first()
    return None if row is None else _to_row(row)


def active_job_id(
    session: Session, project_id: uuid.UUID | None, group: str, scope: str
) -> uuid.UUID | None:
    """The id of the active job holding an exclusive group and scope, as the index sees it."""
    statement = text(
        'SELECT id FROM jobs WHERE project_id IS NOT DISTINCT FROM :project AND '
        'exclusive_group = :grp AND scope = :scope AND status = ANY(:active) LIMIT 1'
    )
    found = session.execute(
        statement,
        {'project': project_id, 'grp': group, 'scope': scope, 'active': sorted(js.ACTIVE)},
    ).scalar_one_or_none()
    return None if found is None else uuid.UUID(str(found))


def active_param_values(session: Session, kind: str, key: str) -> set[str]:
    """The ``params[key]`` of every active job of ``kind`` that has one (all projects)."""
    statement = text(
        'SELECT params ->> :key FROM jobs WHERE kind = :kind AND status = ANY(:active) '
        'AND params ->> :key IS NOT NULL'
    )
    rows = session.execute(statement, {'key': key, 'kind': kind, 'active': sorted(js.ACTIVE)})
    return {str(value) for value in rows.scalars()}


def _by_idempotency(session: Session, new: NewJob) -> JobRow | None:
    row = (
        session.execute(
            select(*_ROW_COLUMNS).where(
                Job.project_id.is_not_distinct_from(new.project_id),
                Job.kind == new.kind,
                Job.idempotency_key == new.idempotency_key,
            )
        )
        .mappings()
        .first()
    )
    return None if row is None else _to_row(row)


def insert_queued(session: Session, new: NewJob) -> Inserted:
    """Insert a ``queued`` row inside a savepoint.

    A ``unique_violation`` aborts only the savepoint (PostgreSQL refuses every statement of an
    aborted transaction, https://www.postgresql.org/docs/current/sql-savepoint.html); after the
    rollback to it the same transaction reads the active job (``JobBusyError``) or, for a repeated
    idempotency key, the first job (``created=False``). A race with a committed delete of the
    holder is still reported busy with ``active_job_id=None``.
    """
    values = {
        'project_id': new.project_id,
        'kind': new.kind,
        'scope': new.scope,
        'exclusive_group': new.exclusive_group,
        'queue': new.queue,
        'status': js.QUEUED,
        'params': dict(new.params),
        'auto_resume': new.auto_resume,
        'max_attempts': new.max_attempts,
        'max_queue_wait': new.max_queue_wait,
        'idempotency_key': new.idempotency_key,
        'parent_job_id': new.parent_job_id,
        'requested_by': new.requested_by,
        'queued_at': text('now()'),
    }
    try:
        with session.begin_nested():
            created = (
                session.execute(insert(Job).values(**values).returning(*_ROW_COLUMNS))
                .mappings()
                .one()
            )
    except IntegrityError as exc:
        constraint = getattr(getattr(exc.orig, 'diag', None), 'constraint_name', None)
        if constraint == UQ_IDEMPOTENCY:
            existing = _by_idempotency(session, new)
            if existing is not None:
                return Inserted(existing, created=False)
        if constraint == UQ_ACTIVE and new.exclusive_group is not None:
            raise JobBusyError(
                active_job_id(session, new.project_id, new.exclusive_group, new.scope)
            ) from exc
        raise
    return Inserted(_to_row(created), created=True)


@dataclass(frozen=True)
class CarriedJob:
    """A job row to be written into another database, with the public id of the person who started it (``None``
    for the system): a ``user_key`` is this database's own and means nothing in the other one."""

    row: JobRow
    person_id: uuid.UUID | None


def get_carried(session: Session, job_id: uuid.UUID) -> CarriedJob | None:
    """The job by id with its person's public id, for :func:`insert_finished_copy` in another database."""
    query = (
        select(*_ROW_COLUMNS, User.id.label('person_id'))
        .outerjoin(User, User.user_key == Job.requested_by_user_key)
        .where(Job.id == job_id)
    )
    found = session.execute(query).mappings().first()
    return None if found is None else CarriedJob(row=_to_row(found), person_id=found['person_id'])


def _person_key_there(person_id: uuid.UUID | None) -> Any:
    """The person's key in the database written to, else its owner's (the person is not in that copy of the
    library, and the install's owner can always read the job); ``None`` for a job the system started."""
    if person_id is None:
        return None
    by_id = select(User.user_key).where(User.id == person_id).scalar_subquery()
    owner = select(User.user_key).where(User.is_owner).scalar_subquery()
    return func.coalesce(by_id, owner)


def insert_finished_copy(session: Session, job: CarriedJob, result: Mapping[str, Any]) -> bool:
    """Write ``job`` as a ``completed`` job into another database (the restore's: the job that prepared it is a row
    of the database the swap sets aside, and a client polling ``GET /jobs/<id>`` must still find it after the swap).
    ``GET /jobs/<id>`` shows a deployment job only to the person who started it, so the copy names that person by
    their key in the other database (:func:`_person_key_there`). The lease is left out: it belongs to the other
    database. False when the id is there."""
    row = job.row
    values = {
        'id': row.id,
        'project_id': row.project_id,
        'kind': row.kind,
        'scope': row.scope,
        'exclusive_group': row.exclusive_group,
        'queue': row.queue,
        'status': js.COMPLETED,
        'params': row.params,
        'progress': row.progress,
        'result': dict(result),
        'attempt': row.attempt,
        'max_attempts': row.max_attempts,
        'max_queue_wait': row.max_queue_wait,
        'requested_by': row.requested_by,
        'requested_by_user_key': _person_key_there(job.person_id),
        'created_at': row.created_at,
        'queued_at': row.queued_at,
        'started_at': row.started_at,
        'finished_at': text('now()'),
    }
    written = session.execute(
        pg_insert(Job)
        .values(**values)
        .on_conflict_do_nothing(index_elements=['id'])
        .returning(Job.id)
    )
    return written.first() is not None


def mark_dispatched(session: Session, job_id: uuid.UUID) -> None:
    session.execute(
        text(
            'UPDATE jobs SET dispatch_count = dispatch_count + 1, last_dispatched_at = now() '
            "WHERE id = :id AND status = 'queued'"
        ),
        {'id': job_id},
    )


def fail_queued(
    session: Session, job_id: uuid.UUID, error_code: str, error_message: str | None = None
) -> JobRow | None:
    """``queued -> failed`` (broker down at start, attempts exhausted, project unavailable...)."""
    row = (
        session.execute(
            text(
                "UPDATE jobs SET status = 'failed', error_code = :code, error_message = :msg, "
                'finished_at = now(), updated_at = now() '
                "WHERE id = :id AND status = 'queued' RETURNING *"
            ),
            {'id': job_id, 'code': error_code, 'msg': error_message},
        )
        .mappings()
        .first()
    )
    return None if row is None else _to_row(row)


# --- the wrapper's side -----------------------------------------------------------------------


@dataclass(frozen=True)
class JobHead:
    """What the wrapper reads under deployment scope before it knows the project."""

    id: uuid.UUID
    project_id: uuid.UUID | None
    kind: str
    project_slug: str | None
    project_status: str | None


def read_head(session: Session, job_id: uuid.UUID) -> JobHead | None:
    row = session.execute(
        text(
            'SELECT j.id, j.project_id, j.kind, p.slug AS project_slug, p.status AS project_status '
            'FROM jobs j '
            'LEFT JOIN projects p ON p.id = j.project_id WHERE j.id = :id'
        ),
        {'id': job_id},
    ).first()
    if row is None:
        return None
    return JobHead(row.id, row.project_id, row.kind, row.project_slug, row.project_status)


@dataclass(frozen=True)
class Claimed:
    job: JobRow


@dataclass(frozen=True)
class ClaimRefused:
    """No row matched. ``reason`` is ``missing``, ``exhausted``, ``queue_paused`` or ``not_queued``."""

    reason: str
    status: str | None = None


_CLAIM = text(
    "UPDATE jobs SET status = 'running', attempt = attempt + 1, "
    'fencing_token = fencing_token + 1, owner = :owner, heartbeat_at = now(), '
    'lease_expires_at = now() + make_interval(secs => CAST(:ttl AS double precision)), '
    'started_at = coalesce(started_at, now()), updated_at = now() '
    "WHERE id = :id AND status = 'queued' AND cancel_requested_at IS NULL "
    'AND retry_count < max_attempts AND (kind = ANY(:exempt) OR NOT (EXISTS '
    '(SELECT 1 FROM queue_controls q WHERE q.queue = jobs.queue AND q.paused_at IS NOT NULL) '
    "OR EXISTS (SELECT 1 FROM deployment_settings d WHERE d.key = 'vlm_paused_for_training' "
    "AND (d.value #> '{sequencer,held_queues}') @> to_jsonb(jobs.queue)))) RETURNING *"
)


def claim(session: Session, job_id: uuid.UUID, owner: str, ttl_s: int) -> Claimed | ClaimRefused:
    """One statement admits one delivery: ``queued`` to ``running``, token and attempt up by one.

    Refuses a cancel-requested row and one whose retry budget is spent; a paused, cancelled,
    terminal, running or interrupted row is a stale or duplicate message and also matches
    nothing. A queued row of a held queue (a person's ``queue_controls`` row, or the home sequencer's
    ``held_queues`` in ``deployment_settings('vlm_paused_for_training')``) matches nothing either, unless its kind
    runs the erasure runner: it stays ``queued`` with its attempt untouched. The ``job_attempts`` row is
    inserted in the same transaction.
    """
    row = (
        session.execute(
            _CLAIM,
            {'id': job_id, 'owner': owner, 'ttl': ttl_s, 'exempt': sorted(EXEMPT_KINDS)},
        )
        .mappings()
        .first()
    )
    if row is None:
        return _refusal(session, job_id)
    claimed = _to_row(row)
    session.execute(
        text(
            'INSERT INTO job_attempts (job_id, attempt, fencing_token, owner) '
            'VALUES (:id, :attempt, :token, :owner)'
        ),
        {
            'id': job_id,
            'attempt': claimed.attempt,
            'token': claimed.fencing_token,
            'owner': owner,
        },
    )
    return Claimed(claimed)


_REFUSAL = text(
    'SELECT status, retry_count, max_attempts, cancel_requested_at IS NOT NULL AS cancelling, '
    'kind <> ALL(:exempt) AND (EXISTS (SELECT 1 FROM queue_controls q '
    'WHERE q.queue = jobs.queue AND q.paused_at IS NOT NULL) '
    "OR EXISTS (SELECT 1 FROM deployment_settings d WHERE d.key = 'vlm_paused_for_training' "
    "AND (d.value #> '{sequencer,held_queues}') @> to_jsonb(jobs.queue))) AS held "
    'FROM jobs WHERE id = :id'
)


def _refusal(session: Session, job_id: uuid.UUID) -> ClaimRefused:
    row = session.execute(_REFUSAL, {'id': job_id, 'exempt': sorted(EXEMPT_KINDS)}).first()
    if row is None:
        return ClaimRefused('missing')
    if row.status == js.QUEUED and row.retry_count >= row.max_attempts:
        return ClaimRefused('exhausted', row.status)
    if row.status == js.QUEUED and row.held and not row.cancelling:
        return ClaimRefused('queue_paused', row.status)
    return ClaimRefused('not_queued', row.status)


@dataclass(frozen=True)
class Control:
    """What a fenced heartbeat, progress or checkpoint write learns about the row."""

    status: str
    cancel_requested: bool
    pause_requested: bool
    pause_reason: str | None


def _control(row: Any) -> Control | None:
    if row is None:
        return None
    return Control(row.status, row.cancel_requested, row.pause_requested, row.pause_reason)


def heartbeat(session: Session, job_id: uuid.UUID, token: int, ttl_s: int) -> Control | None:
    """Renew the lease; ``None`` means the token no longer holds the row (``Lost``).

    Touches only ``heartbeat_at`` and ``lease_expires_at``, which are in no index, so the update
    stays heap-only (``tests/db/test_jobs_hot_updates.py``).
    """
    row = session.execute(
        text(
            'UPDATE jobs SET heartbeat_at = now(), '
            'lease_expires_at = now() + make_interval(secs => CAST(:ttl AS double precision)) '
            "WHERE id = :id AND fencing_token = :token AND status IN ('running', 'cancelling') "
            'RETURNING status, cancel_requested_at IS NOT NULL AS cancel_requested, '
            'pause_requested_at IS NOT NULL AS pause_requested, pause_reason'
        ),
        {'id': job_id, 'token': token, 'ttl': ttl_s},
    ).first()
    return _control(row)


def progress(
    session: Session, job_id: uuid.UUID, token: int, snapshot: Mapping[str, Any]
) -> Control | None:
    """Fenced progress write (a full snapshot, not a delta). ``None``: ``Lost``."""
    row = session.execute(
        text(
            'UPDATE jobs SET progress = CAST(:progress AS jsonb), progress_updated_at = now() '
            "WHERE id = :id AND fencing_token = :token AND status IN ('running', 'cancelling') "
            'RETURNING status, cancel_requested_at IS NOT NULL AS cancel_requested, '
            'pause_requested_at IS NOT NULL AS pause_requested, pause_reason'
        ),
        {'id': job_id, 'token': token, 'progress': _json(snapshot)},
    ).first()
    return _control(row)


def checkpoint(
    session: Session, job_id: uuid.UUID, token: int, cursor: Mapping[str, Any] | None
) -> Control | None:
    """Fenced resume-cursor write. ``None``: ``Lost``."""
    row = session.execute(
        text(
            'UPDATE jobs SET checkpoint = CAST(:cursor AS jsonb) '
            "WHERE id = :id AND fencing_token = :token AND status IN ('running', 'cancelling') "
            'RETURNING status, cancel_requested_at IS NOT NULL AS cancel_requested, '
            'pause_requested_at IS NOT NULL AS pause_requested, pause_reason'
        ),
        {'id': job_id, 'token': token, 'cursor': None if cursor is None else _json(cursor)},
    ).first()
    return _control(row)


_DROP_BEGUN_COPY = text(
    "UPDATE jobs SET checkpoint = (checkpoint - 'placing') #- '{stills,landing}' "
    'WHERE id = :id AND (status = ANY(:over) '
    "OR (status = 'interrupted' AND NOT auto_resume))"
)


def drop_begun_copy(session: Session, job_id: uuid.UUID) -> None:
    """Forget what a stopped copy job had begun, once it is settled. A job that runs again keeps it."""
    session.execute(_DROP_BEGUN_COPY, {'id': job_id, 'over': sorted(js.TERMINAL)})


# The totals of a run that settles several batches at once: each statement adds its delta to what the
# row holds when it runs (one count per key; ``decode_routes`` one per route, the routes of both sides
# kept), so no settlement overwrites another's. A key the checkpoint holds and the delta does not name
# is kept as it is.
_CHECKPOINT_ADD = text(
    """
    UPDATE jobs SET checkpoint = coalesce(checkpoint, '{}'::jsonb)
      || coalesce((
           SELECT jsonb_object_agg(
                    d.key, coalesce((jobs.checkpoint ->> d.key)::bigint, 0) + d.value::bigint)
           FROM jsonb_each_text(CAST(:delta AS jsonb) - 'decode_routes') d), '{}'::jsonb)
      || jsonb_build_object('decode_routes', coalesce((
           SELECT jsonb_object_agg(
                    k.route,
                    coalesce((jobs.checkpoint -> 'decode_routes' ->> k.route)::bigint, 0)
                    + coalesce((CAST(:delta AS jsonb) -> 'decode_routes' ->> k.route)::bigint, 0))
           FROM (SELECT jsonb_object_keys(
                          coalesce(jobs.checkpoint -> 'decode_routes', '{}'::jsonb)) AS route
                 UNION
                 SELECT jsonb_object_keys(
                          coalesce(CAST(:delta AS jsonb) -> 'decode_routes', '{}'::jsonb))) k
         ), '{}'::jsonb))
    WHERE id = :id AND fencing_token = :token AND status IN ('running', 'cancelling')
    RETURNING status, cancel_requested_at IS NOT NULL AS cancel_requested,
        pause_requested_at IS NOT NULL AS pause_requested, pause_reason
    """
)


def checkpoint_add(
    session: Session, job_id: uuid.UUID, token: int, delta: Mapping[str, Any]
) -> Control | None:
    """Fenced add to the resume cursor: every number of ``delta`` is added to the one the cursor
    holds (``decode_routes``, a mapping of numbers, per route). ``None``: ``Lost``."""
    row = session.execute(
        _CHECKPOINT_ADD, {'id': job_id, 'token': token, 'delta': _json(delta)}
    ).first()
    return _control(row)


def request_pause(session: Session, job_id: uuid.UUID, token: int, reason: str) -> bool:
    """The handler asks for its own pause (``audit``, ``budget``...). ``False``: ``Lost``."""
    row = session.execute(
        text(
            'UPDATE jobs SET pause_requested_at = coalesce(pause_requested_at, now()), '
            'pause_reason = coalesce(pause_reason, :reason) '
            "WHERE id = :id AND fencing_token = :token AND status = 'running' RETURNING 1"
        ),
        {'id': job_id, 'token': token, 'reason': reason},
    ).first()
    return row is not None


def _json(value: Mapping[str, Any]) -> str:
    """Strict JSON: jsonb refuses NaN and Infinity, so they fail here, naming the cause, not in the database."""
    try:
        return json.dumps(value, default=str, allow_nan=False)
    except ValueError as exc:
        raise ValueError(f'a job value is not valid JSON: {exc}') from exc


def _end_attempt(
    session: Session,
    row: JobRow,
    outcome: str,
    error_code: str | None,
    error_message: str | None,
) -> None:
    session.execute(
        text(
            'UPDATE job_attempts SET ended_at = now(), outcome = :outcome, '
            'error_code = :code, error_message = :msg WHERE job_id = :id AND attempt = :attempt'
        ),
        {
            'id': row.id,
            'attempt': row.attempt,
            'outcome': outcome,
            'code': error_code,
            'msg': error_message,
        },
    )


# The fenced moves: each names the token and the live statuses, releases the lease and adds
# :bump (1 for an outcome that spends a retry) to retry_count.
_FINISH = text(
    "UPDATE jobs SET status = CASE WHEN status = 'cancelling' THEN 'cancelled' ELSE :status END, "
    'result = CAST(:result AS jsonb), error_code = :code, error_message = :msg, '
    'finished_at = now(), owner = NULL, lease_expires_at = NULL, updated_at = now(), '
    'retry_count = retry_count + :bump '
    "WHERE id = :id AND fencing_token = :token AND status IN ('running', 'cancelling') "
    'RETURNING *'
)
_INTERRUPT = text(
    "UPDATE jobs SET status = CASE WHEN status = 'cancelling' THEN 'cancelled' "
    "ELSE 'interrupted' END, "
    "finished_at = CASE WHEN status = 'cancelling' THEN now() END, "
    'owner = NULL, lease_expires_at = NULL, updated_at = now(), retry_count = retry_count + :bump '
    "WHERE id = :id AND fencing_token = :token AND status IN ('running', 'cancelling') "
    'RETURNING *'
)
_PAUSE_RUNNING = text(
    "UPDATE jobs SET status = 'paused', pause_reason = coalesce(pause_reason, :reason, 'user'), "
    'owner = NULL, lease_expires_at = NULL, updated_at = now(), retry_count = retry_count + :bump '
    "WHERE id = :id AND fencing_token = :token AND status = 'running' "
    'AND (pause_requested_at IS NOT NULL OR CAST(:reason AS varchar) IS NOT NULL) RETURNING *'
)
_QUEUE_YIELD = text(
    "UPDATE jobs SET status = 'queued', queued_at = now(), last_dispatched_at = NULL, "
    'owner = NULL, lease_expires_at = NULL, updated_at = now(), retry_count = retry_count + :bump '
    "WHERE id = :id AND fencing_token = :token AND status = 'running' RETURNING *"
)


def _fenced_move(
    session: Session,
    statement: TextClause,
    job_id: uuid.UUID,
    token: int,
    *,
    outcome: str,
    params: Mapping[str, Any],
    error_code: str | None = None,
    error_message: str | None = None,
) -> JobRow | None:
    bump = 1 if outcome in RETRY_OUTCOMES else 0
    row = (
        session.execute(statement, {'id': job_id, 'token': token, 'bump': bump, **params})
        .mappings()
        .first()
    )
    if row is None:
        return None
    moved = _to_row(row)
    _end_attempt(session, moved, outcome, error_code, error_message)
    return moved


def finish(
    session: Session,
    job_id: uuid.UUID,
    token: int,
    *,
    status: str,
    outcome: str,
    result: Mapping[str, Any] | None = None,
    error_code: str | None = None,
    error_message: str | None = None,
) -> JobRow | None:
    """The fenced terminal write. ``None``: ``Lost``, nothing was written.

    A row that is ``cancelling`` can only end ``cancelled`` (the transition table has no other
    exit), so a handler that finishes or fails after a cancel request is recorded cancelled with
    its result or error kept.
    """
    if status not in FINISH_STATUSES:
        raise ValueError(f'not a terminal status: {status}')
    params = {
        'status': status,
        'result': None if result is None else _json(result),
        'code': error_code,
        'msg': error_message,
    }
    moved = _fenced_move(
        session,
        _FINISH,
        job_id,
        token,
        outcome=outcome,
        params=params,
        error_code=error_code,
        error_message=error_message,
    )
    if moved is not None and moved.status != status:
        _end_attempt(session, moved, 'cancelled', error_code, error_message)
    return moved


def interrupt(session: Session, job_id: uuid.UUID, token: int) -> JobRow | None:
    """Worker shutdown: ``running -> interrupted`` (``cancelling -> cancelled``); spends a retry."""
    return _fenced_move(session, _INTERRUPT, job_id, token, outcome='interrupted', params={})


def pause_running(
    session: Session, job_id: uuid.UUID, token: int, reason: str | None = None
) -> JobRow | None:
    """The handler stopped at a boundary after a pause request: ``running -> paused``."""
    return _fenced_move(
        session, _PAUSE_RUNNING, job_id, token, outcome='paused', params={'reason': reason}
    )


def queue_yield(session: Session, job_id: uuid.UUID, token: int) -> JobRow | None:
    """A sliced job gives way at a boundary: ``running -> queued``; no retry is spent."""
    return _fenced_move(session, _QUEUE_YIELD, job_id, token, outcome='yielded', params={})


# --- user controls ----------------------------------------------------------------------------


def cancel(session: Session, job_id: uuid.UUID, requested_by: str) -> JobRow | None:
    """Cancel in one statement (02b section 3.3); a database write only, never a Celery revoke.

    ``queued``, ``paused`` and ``interrupted`` end ``cancelled`` at once; ``running`` becomes
    ``cancelling`` and the wrapper writes ``cancelled``; ``cancelling`` stays as it is. ``None``
    when the row is missing or already terminal.
    """
    row = (
        session.execute(
            text(
                'UPDATE jobs SET cancel_requested_at = coalesce(cancel_requested_at, now()), '
                'cancel_requested_by = coalesce(cancel_requested_by, :by), '
                "status = CASE WHEN status IN ('queued', 'paused', 'interrupted') "
                "THEN 'cancelled' ELSE 'cancelling' END, "
                "finished_at = CASE WHEN status IN ('queued', 'paused', 'interrupted') "
                'THEN now() END, '
                "updated_at = CASE WHEN status IN ('queued', 'paused', 'interrupted') "
                'THEN now() ELSE updated_at END '
                "WHERE id = :id AND status IN ('queued', 'running', 'paused', 'interrupted', "
                "'cancelling') RETURNING *"
            ),
            {'id': job_id, 'by': requested_by},
        )
        .mappings()
        .first()
    )
    return None if row is None else _to_row(row)


def pause(session: Session, job_id: uuid.UUID, reason: str) -> JobRow | None:
    """A pause request (02b section 3.3): ``queued`` pauses at once, ``running`` is asked to.

    ``paused`` is returned unchanged. ``None`` when the row cannot be paused from where it is
    (missing, terminal, ``interrupted``, ``cancelling``); the caller reads it to tell which.
    """
    row = (
        session.execute(
            text(
                "UPDATE jobs SET status = CASE WHEN status = 'queued' THEN 'paused' ELSE status END, "
                'pause_requested_at = coalesce(pause_requested_at, now()), '
                'pause_reason = coalesce(pause_reason, :reason), '
                "updated_at = CASE WHEN status = 'queued' THEN now() ELSE updated_at END "
                "WHERE id = :id AND status IN ('queued', 'running', 'paused') "
                'RETURNING *'
            ),
            {'id': job_id, 'reason': reason},
        )
        .mappings()
        .first()
    )
    return None if row is None else _to_row(row)


def withdraw_pause(session: Session, job_id: uuid.UUID) -> JobRow | None:
    """Clear the pause asked of a job that is still ``running``; ``None``: there was none to clear."""
    row = (
        session.execute(
            text(
                'UPDATE jobs SET pause_requested_at = NULL, pause_reason = NULL, updated_at = now() '
                "WHERE id = :id AND status = 'running' AND pause_requested_at IS NOT NULL "
                'RETURNING *'
            ),
            {'id': job_id},
        )
        .mappings()
        .first()
    )
    return None if row is None else _to_row(row)


_REQUEUE_DRAINED = text(
    "UPDATE jobs SET status = CASE WHEN status = 'paused' THEN 'queued' ELSE status END, "
    "queued_at = CASE WHEN status = 'paused' THEN now() ELSE queued_at END, "
    "last_dispatched_at = CASE WHEN status = 'paused' THEN NULL ELSE last_dispatched_at END, "
    'pause_requested_at = NULL, pause_reason = NULL, updated_at = now() '
    "WHERE status IN ('paused', 'running') AND pause_reason = 'user' AND pause_requested_at >= :since "
    'RETURNING *'
)


def requeue_drained(session: Session, since: dt.datetime) -> list[JobRow]:
    """Take back what a restore's drain did in this database from ``since`` on, when the maintenance already
    refused every person's write: a job it paused is queued again (the reaper dispatches it) and a pause it had
    only asked for is withdrawn. A pause asked for before ``since`` stays. Returns the jobs changed."""
    found = session.execute(_REQUEUE_DRAINED, {'since': since}).mappings()
    return [_to_row(r) for r in found]


def resume(session: Session, job_id: uuid.UUID) -> JobRow | None:
    """``paused`` or ``interrupted`` back to ``queued``; the caller dispatches after the commit.

    Runs in a savepoint: the singleton index may refuse the move when another job of the group
    became active meanwhile (``JobBusyError``). ``None``: the row is not resumable.
    """
    try:
        with session.begin_nested():
            row = (
                session.execute(
                    text(
                        "UPDATE jobs SET status = 'queued', pause_requested_at = NULL, "
                        'pause_reason = NULL, queued_at = now(), last_dispatched_at = NULL, '
                        'updated_at = now() '
                        "WHERE id = :id AND status IN ('paused', 'interrupted') "
                        'RETURNING *'
                    ),
                    {'id': job_id},
                )
                .mappings()
                .first()
            )
    except IntegrityError as exc:
        constraint = getattr(getattr(exc.orig, 'diag', None), 'constraint_name', None)
        if constraint != UQ_ACTIVE:
            raise
        held = get(session, job_id)
        busy = None
        if held is not None and held.exclusive_group is not None:
            busy = active_job_id(session, held.project_id, held.exclusive_group, held.scope)
        raise JobBusyError(busy) from exc
    return None if row is None else _to_row(row)
