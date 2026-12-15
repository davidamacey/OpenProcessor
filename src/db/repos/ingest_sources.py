"""Ingest sources and the files each one has seen: the queue a bulk run drains.

``ingest_sources`` holds the definition (kind, config, triggers) and the per-source scan and
trigger state; ``ingest_source_files`` holds one row per discovered file. A file is ``pending``
until a run claims it, ``claimed`` while a run holds it, then ``done`` or ``failed``. A failed
row is retried until it has been tried ``MAX_ATTEMPTS`` times; a row that gave up (or failed for
a reason a retry cannot fix) is *dead* and waits for ``retry_dead``. A *transient* failure (the
engine or database was busy: nothing is wrong with the file) uses no attempt; the row waits until
its ``retry_at`` and the claim skips it until then; a file that fails transiently
``MAX_TRANSIENT_ATTEMPTS`` times is dead like any other, with its last transient error.

Every function takes the caller's sync ``Session`` inside the caller's scoped transaction and
never commits; an async caller wraps one in ``AsyncSession.run_sync``.

The claim is ``FOR UPDATE SKIP LOCKED``: two runners reading the same source take disjoint
batches and never wait for each other
(https://www.postgresql.org/docs/current/sql-select.html#SQL-FOR-UPDATE-SHARE). An insert that
meets a known file does nothing (``ON CONFLICT DO NOTHING``), which is the idempotency of the
whole feature: a replayed event, a repeated scan and an overlapping pass queue nothing twice
(https://www.postgresql.org/docs/current/sql-insert.html#SQL-ON-CONFLICT).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast

from sqlalchemy import and_, delete, func, or_, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError

from src.db.models.datasets import IngestSource, IngestSourceFile
from src.db.params import chunked_rows
from src.db.queries.keyset import keyset_clause, order_terms, sort_spec
from src.db.rowcount import rows_affected
from src.db.vector_names import checked_table
from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy import ColumnElement, Select
    from sqlalchemy.orm import Session
    from sqlalchemy.sql.elements import TextClause

MAX_ATTEMPTS = 3
# Transient failures one file may have before it is failed for good. Each one is a pause of 10 to
# 60 s (``source_queue.RETRY_PAUSE_S``) after a batch that was itself retried by the sender, so
# 20 is a stalled engine or database for 10 to 20 minutes on top of that: well past a restart
# (an engine is ready again in about 30 s, ``source_queue.RETRY_PAUSE_S``), short enough that a
# photo that fails the same way every time ends the run.
MAX_TRANSIENT_ATTEMPTS = 20
PENDING = 'pending'
CLAIMED = 'claimed'
DONE = 'done'
FAILED = 'failed'
_NAME_UNIQUE = 'uq_ingest_sources_project_id_name'


class SourceNameTakenError(Exception):
    """The project already has a source of this name."""


IngestSourceKind = Literal['s3', 'folder', 'manifest']
"""Where a source lists its files from. The column has no CHECK: ``insert`` is the only writer and takes this type."""


@dataclass(frozen=True)
class SourceRow:
    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    kind: IngestSourceKind
    config: dict[str, Any]
    schedule: dict[str, Any]
    enabled: bool
    revision: int
    last_poll_at: dt.datetime | None
    scan_state: dict[str, Any]
    created_at: dt.datetime
    updated_at: dt.datetime


@dataclass(frozen=True)
class ClaimedFile:
    file_key: str
    attempts: int


@dataclass(frozen=True)
class Failure:
    """One failed file: ``terminal`` uses up its attempts; ``retry_in_s`` (a transient failure)
    keeps them and makes the row claimable again that many seconds from now; neither uses one."""

    file_key: str
    error: str
    terminal: bool = False
    retry_in_s: float | None = None


def _row(model: IngestSource) -> SourceRow:
    return SourceRow(
        id=model.id,
        project_id=model.project_id,
        name=model.name,
        kind=cast('IngestSourceKind', model.kind),
        config=dict(model.config),
        schedule=dict(model.schedule),
        enabled=model.enabled,
        revision=model.revision,
        last_poll_at=model.last_poll_at,
        scan_state=dict(model.scan_state or {}),
        created_at=model.created_at,
        updated_at=model.updated_at,
    )


# --- definitions ------------------------------------------------------------------------------


def get(session: Session, source_id: uuid.UUID) -> SourceRow | None:
    found = session.get(IngestSource, source_id)
    return None if found is None else _row(found)


def get_by_name(session: Session, project_id: uuid.UUID, name: str) -> SourceRow | None:
    found = session.execute(
        select(IngestSource).where(IngestSource.project_id == project_id, IngestSource.name == name)
    ).scalar_one_or_none()
    return None if found is None else _row(found)


def list_for_project(session: Session, project_id: uuid.UUID) -> list[SourceRow]:
    found = session.execute(
        select(IngestSource)
        .where(IngestSource.project_id == project_id)
        .order_by(IngestSource.created_at, IngestSource.id)
    ).scalars()
    return [_row(m) for m in found]


def insert(
    session: Session,
    project_id: uuid.UUID,
    *,
    name: str,
    kind: IngestSourceKind,
    config: Mapping[str, Any],
    schedule: Mapping[str, Any],
    enabled: bool = True,
) -> SourceRow:
    model = IngestSource(
        project_id=project_id,
        name=name,
        kind=kind,
        config=dict(config),
        schedule=dict(schedule),
        enabled=enabled,
        scan_state={},
    )
    try:
        with session.begin_nested():
            session.add(model)
            session.flush()
    except IntegrityError as exc:
        if _NAME_UNIQUE in str(exc.orig):
            raise SourceNameTakenError(name) from None
        raise
    session.refresh(model)
    return _row(model)


def update_definition(
    session: Session,
    source_id: uuid.UUID,
    *,
    name: str | None = None,
    config: Mapping[str, Any] | None = None,
    schedule: Mapping[str, Any] | None = None,
    enabled: bool | None = None,
) -> SourceRow | None:
    """Replace the named parts of a definition; the revision advances by one."""
    given = {
        'name': name,
        'config': None if config is None else dict(config),
        'schedule': None if schedule is None else dict(schedule),
        'enabled': enabled,
    }
    values: dict[str, Any] = {
        'revision': IngestSource.revision + 1,
        'updated_at': func.now(),
        **{k: v for k, v in given.items() if v is not None},
    }
    try:
        with session.begin_nested():
            changed = session.execute(
                update(IngestSource)
                .where(IngestSource.id == source_id)
                .values(**values)
                .returning(IngestSource.id)
            ).scalar_one_or_none()
    except IntegrityError as exc:
        if _NAME_UNIQUE in str(exc.orig):
            raise SourceNameTakenError(str(name)) from None
        raise
    return None if changed is None else get(session, source_id)


def delete_source(session: Session, source_id: uuid.UUID) -> bool:
    """Remove the definition; its files go with it (``ON DELETE CASCADE``)."""
    return (
        session.execute(
            delete(IngestSource).where(IngestSource.id == source_id).returning(IngestSource.id)
        ).scalar_one_or_none()
        is not None
    )


# --- scan and trigger state -------------------------------------------------------------------


def state_get(session: Session, source_id: uuid.UUID, key: str, default: Any = None) -> Any:
    state = session.execute(
        select(IngestSource.scan_state).where(IngestSource.id == source_id)
    ).scalar_one_or_none()
    return default if not state or key not in state else state[key]


_SET_KEY = text(
    "UPDATE ingest_sources SET scan_state = jsonb_set(coalesce(scan_state, '{}'::jsonb), "
    'ARRAY[:key], CAST(:value AS jsonb)), updated_at = now() WHERE id = :id'
)
_MERGE = text(
    "UPDATE ingest_sources SET scan_state = coalesce(scan_state, '{}'::jsonb) || "
    'CAST(:value AS jsonb), updated_at = now() WHERE id = :id'
)


def state_set(session: Session, source_id: uuid.UUID, key: str, value: Any) -> None:
    """Set one key of the state; the other keys are untouched (a scan thread and a webhook do not
    overwrite each other)."""
    session.execute(_SET_KEY, {'id': source_id, 'key': key, 'value': json.dumps(value)})


def state_update(session: Session, source_id: uuid.UUID, values: Mapping[str, Any]) -> None:
    """Merge ``values`` into the state; a ``None`` value is stored as JSON null."""
    session.execute(_MERGE, {'id': source_id, 'value': json.dumps(dict(values))})


def state_add(session: Session, source_id: uuid.UUID, amounts: Mapping[str, int]) -> None:
    """Add to several counters of the state in one statement each (webhook totals)."""
    session.execute(
        select(IngestSource.id).where(IngestSource.id == source_id).with_for_update()
    ).scalar_one_or_none()
    for key, amount in amounts.items():
        current = state_get(session, source_id, key, 0)
        state_set(session, source_id, key, int(current or 0) + amount)


# --- files ------------------------------------------------------------------------------------


def enqueue(session: Session, source_id: uuid.UUID, file_keys: Sequence[str]) -> tuple[int, int]:
    """Insert the keys not yet known as ``pending``; returns ``(queued, duplicates)``."""
    keys = list(dict.fromkeys(file_keys))
    queued = 0
    rows = [{'source_id': source_id, 'file_key': k, 'status': PENDING} for k in keys]
    for chunk in chunked_rows(rows):
        inserted = session.execute(
            pg_insert(IngestSourceFile)
            .values(chunk)
            .on_conflict_do_nothing(index_elements=['source_id', 'file_key'])
            .returning(IngestSourceFile.file_key)
        )
        queued += len(inserted.all())
    return queued, len(file_keys) - queued


_CLAIM = text(
    """
    WITH picked AS (
      SELECT file_key FROM ingest_source_files
      WHERE source_id = :source AND (status = 'pending' OR (status = 'failed' AND attempts < :max))
        AND (retry_at IS NULL OR retry_at <= now())
      ORDER BY enqueued_at, file_key
      LIMIT :n
      FOR UPDATE SKIP LOCKED
    )
    UPDATE ingest_source_files f
    SET status = 'claimed', job_id = :job, retry_at = NULL, updated_at = now()
    FROM picked
    WHERE f.source_id = :source AND f.file_key = picked.file_key
    RETURNING f.file_key, f.attempts
    """
)


def claim(
    session: Session, source_id: uuid.UUID, job_id: uuid.UUID, limit: int
) -> list[ClaimedFile]:
    """Take up to ``limit`` files for the run ``job_id``, oldest first, skipping rows another
    runner holds locked."""
    rows = session.execute(
        _CLAIM, {'source': source_id, 'job': job_id, 'n': limit, 'max': MAX_ATTEMPTS}
    )
    return sorted((ClaimedFile(r.file_key, r.attempts) for r in rows), key=lambda c: c.file_key)


def release_claims(session: Session, source_id: uuid.UUID, job_id: uuid.UUID | None = None) -> int:
    """Put ``claimed`` rows of the source back to ``pending``: those of run ``job_id``, or, with
    no job, every one (a run starts only when none is live, so none is held by a live one)."""
    where = [IngestSourceFile.source_id == source_id, IngestSourceFile.status == CLAIMED]
    if job_id is not None:
        where.append(IngestSourceFile.job_id == job_id)
    return rows_affected(
        session.execute(
            update(IngestSourceFile).where(*where).values(status=PENDING, updated_at=func.now())
        )
    )


_MARK_DONE = text(
    """
    UPDATE ingest_source_files f
    SET status = 'done', job_id = :job, image_id = v.image_id, error = NULL, updated_at = now()
    FROM (SELECT unnest(CAST(:keys AS text[])) AS file_key,
                 unnest(CAST(:images AS text[])) AS image_id) v
    WHERE f.source_id = :source AND f.file_key = v.file_key
    """
)
# A transient failure (``retry_in`` set) adds one to ``transient_attempts`` and the row waits; the
# one that reaches ``:max_transient`` uses up ``attempts`` like a terminal failure, so the row is
# dead (``attempts >= :max``), keeps its last transient error and is not claimed again. The
# RETURNING clause reads the new row: ``exhausted`` is true exactly for those rows.
_MARK_FAILED = text(
    """
    UPDATE ingest_source_files f
    SET status = 'failed', job_id = :job, error = v.error, updated_at = now(),
        transient_attempts = f.transient_attempts + CASE WHEN v.retry_in IS NULL THEN 0 ELSE 1 END,
        attempts = CASE WHEN v.terminal THEN :max
                        WHEN v.retry_in IS NULL THEN f.attempts + 1
                        WHEN f.transient_attempts + 1 >= :max_transient THEN :max
                        ELSE f.attempts END,
        retry_at = CASE WHEN v.retry_in IS NULL OR f.transient_attempts + 1 >= :max_transient
                        THEN NULL
                        ELSE now() + make_interval(secs => v.retry_in) END
    FROM (SELECT unnest(CAST(:keys AS text[])) AS file_key,
                 unnest(CAST(:errors AS text[])) AS error,
                 unnest(CAST(:terminals AS boolean[])) AS terminal,
                 unnest(CAST(:retry_in AS double precision[])) AS retry_in) v
    WHERE f.source_id = :source AND f.file_key = v.file_key AND f.status <> 'done'
    RETURNING f.file_key, (v.retry_in IS NOT NULL AND f.transient_attempts >= :max_transient)
        AS exhausted
    """
)


def mark_done(
    session: Session,
    source_id: uuid.UUID,
    job_id: uuid.UUID,
    rows: Sequence[tuple[str, str | None]],
) -> None:
    """Settle ``(file_key, image_id)`` rows as ``done``."""
    if rows:
        session.execute(
            _MARK_DONE,
            {
                'source': source_id,
                'job': job_id,
                'keys': [k for k, _ in rows],
                'images': [i for _, i in rows],
            },
        )


# Photos this run stored whose file no queue row has settled: the run died between the store and the
# settlement, or a batch was sent again after the route failed part-way, and the file is sent again.
# ``ingest_source_files.image_id`` is text in the wire form of the batch answer (32 hex digits, what
# ``mark_done`` is given), while PostgreSQL prints a uuid with dashes: the NOT EXISTS compares the
# wire form. Each photo comes back with what its store holds, one grouped read: its items, and of
# those the ones with a vector in the primary item space or a ``failed`` gap there (the states of
# ``vector_state_counts``, probed by their primary keys the same way) and its decode route. Plan:
# ``uq_photos_image_id`` for the photos, ``ix_ingest_source_files_image`` for the NOT EXISTS,
# ``ix_items_photo_key`` for the items, the vector table's and ``pk_vector_gaps``' primary keys.
_STORED_BY_RUN = (
    'SELECT t.image_id AS image_id, t.decode_route AS decode_route, '
    'count(t.item_key)::bigint AS n_items, count(t.has_vector)::bigint AS n_embedded, '
    "count(*) FILTER (WHERE t.has_vector IS NULL AND t.gap_reason = 'failed')::bigint "
    'AS n_embed_failed '
    'FROM (SELECT p.image_id, p.decode_route, i.item_key, '
    '(SELECT 1 FROM {table} v WHERE v.subject_key = i.item_key) AS has_vector, '
    '(SELECT g.reason FROM vector_gaps g WHERE g.space_id = :space '
    'AND g.subject_key = i.item_key) AS gap_reason '
    'FROM photos p LEFT JOIN items i ON i.photo_key = p.photo_key '
    "WHERE p.project_id = :project AND p.media_kind = 'photo' "
    'AND p.image_id = ANY(CAST(:ids AS uuid[])) AND p.ingest_run_tag = :run '
    'AND NOT EXISTS (SELECT 1 FROM ingest_source_files f '
    "WHERE f.source_id = :source AND f.image_id = replace(p.image_id::text, '-', '') "
    "AND f.status = 'done')) t "
    'GROUP BY t.image_id, t.decode_route'
)


def stored_by_run_statement(vector_table: str) -> TextClause:
    """``_STORED_BY_RUN`` over the primary item space's vector table (a checked name)."""
    return text(_STORED_BY_RUN.format(table=checked_table(vector_table)))  # nosec B608


class StoredPhoto(NamedTuple):
    """What the store holds of a photo a run stored: its items, how many have a vector, how many
    have none because the encoder failed (the rest were not selected or not tried), its decode route."""

    n_items: int
    n_embedded: int
    n_embed_failed: int
    decode_route: str


def stored_by_run_unsettled(
    session: Session,
    source_id: uuid.UUID,
    project_id: uuid.UUID,
    run_tag: str,
    image_ids: Sequence[str],
    *,
    vector_table: str,
    space_id: uuid.UUID,
) -> dict[str, StoredPhoto]:
    """Of ``image_ids``, the photos that ingest run ``run_tag`` stored and that no ``done`` row of
    the source names yet, each with what the store holds of it (``vector_table`` and ``space_id``
    are the project's primary item space). The route answers a file sent again with ``duplicate``
    when the run stored it before it could settle it (a resumed run, or a batch resent after a
    failure): that file is the run's own ingest, and its crops are counted from here, as the route
    counts them only for the answer that stored the photo. ``image_ids`` go in and come out in the
    wire form of the batch answer."""
    if not image_ids:
        return {}
    rows = session.execute(
        stored_by_run_statement(vector_table),
        {
            'source': source_id,
            'project': project_id,
            'run': run_tag,
            'ids': list(image_ids),
            'space': space_id,
        },
    )
    return {
        to_wire(r.image_id): StoredPhoto(r.n_items, r.n_embedded, r.n_embed_failed, r.decode_route)
        for r in rows
    }


def error_text(message: str, kind: str) -> str:
    """The stored ``error``: the reason, led by the failure kind when there is one."""
    return f'[{kind}] {message}'[:300] if kind else message[:300]


def split_error(stored: str) -> tuple[str, str]:
    """``(error_kind, message)`` back out of a stored ``error``."""
    if stored.startswith('[') and '] ' in stored:
        kind, _, message = stored[1:].partition('] ')
        return kind, message
    return '', stored


def mark_failed(
    session: Session, source_id: uuid.UUID, job_id: uuid.UUID, rows: Sequence[Failure]
) -> list[str]:
    """Record failed files. A terminal failure (one a retry cannot fix) uses up the attempts so the
    row is dead at once; a transient one keeps them and sets ``retry_at`` from the database
    clock, until it has failed transiently ``MAX_TRANSIENT_ATTEMPTS`` times (then the row is dead
    as well); any other counts one attempt and is claimable again at once.

    Returns the keys that gave up for the last of those reasons: they will not be claimed again."""
    if not rows:
        return []
    answer = session.execute(
        _MARK_FAILED,
        {
            'source': source_id,
            'job': job_id,
            'max': MAX_ATTEMPTS,
            'max_transient': MAX_TRANSIENT_ATTEMPTS,
            'keys': [r.file_key for r in rows],
            'errors': [r.error for r in rows],
            'terminals': [r.terminal for r in rows],
            'retry_in': [r.retry_in_s for r in rows],
        },
    )
    return [r.file_key for r in answer if r.exhausted]


def retry_dead(session: Session, source_id: uuid.UUID) -> int:
    """Failed rows out of attempts go back to ``pending`` with a clean count."""
    return rows_affected(
        session.execute(
            update(IngestSourceFile)
            .where(
                IngestSourceFile.source_id == source_id,
                IngestSourceFile.status == FAILED,
                IngestSourceFile.attempts >= MAX_ATTEMPTS,
            )
            .values(
                status=PENDING,
                attempts=0,
                transient_attempts=0,
                retry_at=None,
                updated_at=func.now(),
            )
        )
    )


def requeue_all(session: Session, source_id: uuid.UUID) -> int:
    """Every ``done`` or ``failed`` row back to ``pending``: a fresh pass over a one-shot source."""
    return rows_affected(
        session.execute(
            update(IngestSourceFile)
            .where(
                IngestSourceFile.source_id == source_id,
                IngestSourceFile.status.in_((DONE, FAILED)),
            )
            .values(
                status=PENDING,
                attempts=0,
                transient_attempts=0,
                error=None,
                retry_at=None,
                updated_at=func.now(),
            )
        )
    )


_WAITING = text(
    'SELECT count(*), EXTRACT(EPOCH FROM min(retry_at) - now()) FROM ingest_source_files '
    "WHERE source_id = :source AND status = 'failed' AND attempts < :max AND retry_at IS NOT NULL"
)


def waiting(session: Session, source_id: uuid.UUID) -> tuple[int, float] | None:
    """``(rows, seconds until the first is claimable)`` for the files waiting after a transient
    failure, or ``None`` when none waits. The seconds are never negative: a row that is due but
    was not claimed (another runner holds it locked) reads as 0."""
    rows, due = session.execute(_WAITING, {'source': source_id, 'max': MAX_ATTEMPTS}).one()
    return None if not rows else (int(rows), max(0.0, float(due)))


_COUNTS = text(
    'SELECT status, attempts >= :max AS dead, count(*) FROM ingest_source_files '
    'WHERE source_id = :source GROUP BY 1, 2'
)


def counts(session: Session, source_id: uuid.UUID) -> dict[str, int]:
    """Rows per state: ``pending``, ``claimed``, ``done``, ``failed`` (retried by a later run) and
    ``dead`` (out of attempts)."""
    found = {
        (status, dead): n
        for status, dead, n in session.execute(_COUNTS, {'source': source_id, 'max': MAX_ATTEMPTS})
    }
    failed_dead = found.get((FAILED, True), 0)
    return {
        'pending': found.get((PENDING, False), 0) + found.get((PENDING, True), 0),
        'claimed': found.get((CLAIMED, False), 0) + found.get((CLAIMED, True), 0),
        'done': found.get((DONE, False), 0) + found.get((DONE, True), 0),
        'failed': found.get((FAILED, False), 0),
        'dead': failed_dead,
    }


def errors_statement(
    source_id: uuid.UUID, after: tuple[dt.datetime, str] | None, limit: int
) -> Select[IngestSourceFile]:
    """The failed rows of a source, newest first and by file key among equals, from just after the
    ``(updated_at, file_key)`` of the last row served (keyset paging, never OFFSET)."""
    statement = select(IngestSourceFile).where(
        IngestSourceFile.source_id == source_id, IngestSourceFile.status == FAILED
    )
    if after is not None:
        at, key = after
        statement = statement.where(
            or_(
                IngestSourceFile.updated_at < at,
                and_(IngestSourceFile.updated_at == at, IngestSourceFile.file_key > key),
            )
        )
    return statement.order_by(IngestSourceFile.updated_at.desc(), IngestSourceFile.file_key).limit(
        limit
    )


def errors(
    session: Session,
    source_id: uuid.UUID,
    limit: int = 50,
    after: tuple[dt.datetime, str] | None = None,
) -> list[dict[str, Any]]:
    """The most recent failed rows, for the status view; ``at`` is the row's keyset position."""
    rows = session.scalars(errors_statement(source_id, after, limit))
    return [
        {
            'key': r.file_key,
            'state': 'dead' if r.attempts >= MAX_ATTEMPTS else 'failed',
            'attempts': r.attempts,
            'error': split_error(r.error or '')[1],
            'at': r.updated_at,
        }
        for r in rows
    ]


FAILURE_SORT = sort_spec(
    'ingest_failures',
    [],
    tiebreak='file_key',
    tiebreak_kind='text',
    direction='asc',
)
"""A run's failures by file key: the order of the primary key ``(source_id, file_key)``."""


def _run_failures(source_id: uuid.UUID, job_id: uuid.UUID) -> tuple[ColumnElement[bool], ...]:
    return (
        IngestSourceFile.source_id == source_id,
        IngestSourceFile.job_id == job_id,
        IngestSourceFile.status == FAILED,
    )


def failures_statement(
    source_id: uuid.UUID, job_id: uuid.UUID, after: Sequence[Any] | None, limit: int
) -> Select[IngestSourceFile]:
    """The files the run ``job_id`` left failed, ``limit`` of them after the keyset values ``after``
    (the first page when ``None``). A function of its own so the plan test reads the statement the
    application runs."""
    statement = select(IngestSourceFile).where(*_run_failures(source_id, job_id))
    keyset = keyset_clause(FAILURE_SORT, after)
    if keyset.sql:
        statement = statement.where(text(keyset.sql).bindparams(**keyset.params))
    return statement.order_by(text(order_terms(FAILURE_SORT))).limit(limit)


def failures(
    session: Session,
    source_id: uuid.UUID,
    job_id: uuid.UUID,
    *,
    after: Sequence[Any] | None,
    limit: int,
) -> tuple[list[dict[str, str]], int]:
    """``(page, total)`` of the files the run ``job_id`` left ``failed``, as ``path``, ``error``
    and ``error_kind`` (``k0``, the file key, is the keyset value a cursor is minted from); ``total``
    counts every failed file of the run."""
    total = session.execute(
        select(func.count()).select_from(IngestSourceFile).where(*_run_failures(source_id, job_id))
    )
    rows = []
    for r in session.execute(failures_statement(source_id, job_id, after, limit)).scalars():
        kind, message = split_error(r.error or '')
        rows.append({'k0': r.file_key, 'path': r.file_key, 'error': message, 'error_kind': kind})
    return rows, int(total.scalar_one())
