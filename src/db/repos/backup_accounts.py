"""The statements that carry a person's accounts across a restore (chapter 13, lane L-BR).

Two databases and two sessions, both as the superuser (row security does not bind it): ``live`` is read, the restored
database beside it is written, by ``src/services/backup/restore_accounts.py``, which holds the rules. Reads of the
live side are set reads, paged by keyset; writes are batched (``executemany``), never one statement per row.
These run once per restore on the small account tables, so they are bounded by people and keys, not by photos.
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any, Final, cast

from sqlalchemy import and_, bindparam, delete, func, insert, or_, select, text, update

from src.db.models.accounts import ApiKey, AuditEvent, AuthFlow, Passkey, User, UserSession
from src.db.models.phone import PhoneConnectCode
from src.db.repos.deployment_counters import bump_accounts_revision_sync
from src.db.rowcount import rows_affected


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Iterator, Mapping, Sequence

    from sqlalchemy import Table
    from sqlalchemy.orm import Session

PAGE: Final = 1000
"""Rows per read page and per write batch."""
RESTORE_AUDIT_KIND: Final = 'session_revoked'
"""The kind of the one audit row a restore appends (:func:`append_restore_audit`)."""

_USERS: Final = cast('Table', User.__table__)
_SESSIONS: Final = cast('Table', UserSession.__table__)
_KEYS: Final = cast('Table', ApiKey.__table__)
_PASSKEYS: Final = cast('Table', Passkey.__table__)
_FLOWS: Final = cast('Table', AuthFlow.__table__)
_CODES: Final = cast('Table', PhoneConnectCode.__table__)
_AUDIT: Final = cast('Table', AuditEvent.__table__)

SEQUENCES: Final = (
    ('users', 'user_key'),
    ('user_sessions', 'session_key'),
    ('api_keys', 'key_key'),
    ('passkeys', 'passkey_key'),
    ('audit_events', 'event_key'),
)
"""The identity columns a row of the live database is inserted beside (a key is never issued twice)."""

LIVE_OWNER_USED_SQL: Final = text(
    'SELECT EXISTS (SELECT 1 FROM users u WHERE u.is_owner AND ('
    "u.state <> 'pending' OR u.password_hash IS NOT NULL OR u.pin_hash IS NOT NULL "
    'OR u.oidc_subject IS NOT NULL '
    'OR EXISTS (SELECT 1 FROM passkeys p WHERE p.user_key = u.user_key) '
    'OR EXISTS (SELECT 1 FROM user_sessions s WHERE s.user_key = u.user_key) '
    'OR EXISTS (SELECT 1 FROM api_keys k WHERE k.user_key = u.user_key)))'
)
"""Whether the install owner has been used (finding B5): a row that is still the migration's seed (``pending``, no
password, PIN, provider subject, passkey, session or key) is not. One row of ``users`` (``uq_users_owner``); the
sessions are read by the foreign key, which only the owner's one row asks about."""

_SEQUENCE_SQL: Final = (
    "SELECT setval(s.name, s.top) FROM (SELECT pg_get_serial_sequence('{table}', '{column}') AS name, "  # nosec B608  constants only
    '(SELECT max({column}) FROM {table}) AS top) s '
    'WHERE s.top IS NOT NULL AND s.top > coalesce(pg_sequence_last_value(s.name::regclass), 0)'
)
"""Raises the identity sequence of a table to its highest key, and never lowers it."""

REVOKE_SESSIONS_SQL: Final = (
    update(_SESSIONS)
    .where(_SESSIONS.c.revoked_at.is_(None))
    .values(revoked_at=func.now(), revoked_reason='restore')
)
"""Every live session, over the partial index ``ix_user_sessions_user_seen`` (``revoked_at IS NULL``)."""

REVOKE_JOB_KEYS_SQL: Final = (
    update(_KEYS)
    .where(and_(_KEYS.c.job_id.is_not(None), _KEYS.c.revoked_at.is_(None)))
    .values(revoked_at=func.now())
)
"""Every live job key, over the partial index ``ix_api_keys_job`` (``job_id IS NOT NULL AND revoked_at IS NULL``)."""


def _rows(session: Session, statement: Any) -> list[dict[str, Any]]:
    return [dict(r) for r in session.execute(statement).mappings()]


def _paged(
    session: Session, table: Any, key: Any, where: Any = None
) -> Iterator[list[dict[str, Any]]]:
    after: int | None = None
    while True:
        statement = select(table).order_by(key).limit(PAGE)
        conditions = [c for c in (where, None if after is None else key > after) if c is not None]
        if conditions:
            statement = statement.where(and_(*conditions))
        page = _rows(session, statement)
        if not page:
            return
        yield page
        after = page[-1][key.key]


def _batches(rows: Sequence[Mapping[str, Any]]) -> Iterator[list[dict[str, Any]]]:
    for batch in itertools.batched(rows, PAGE):
        yield [dict(r) for r in batch]


# --- the live database (read) -------------------------------------------------------------------------------


def live_owner_used(session: Session) -> bool:
    return bool(session.execute(LIVE_OWNER_USED_SQL).scalar_one())


def people(session: Session) -> list[dict[str, Any]]:
    """Every person, whole rows."""
    return [row for page in _paged(session, _USERS, _USERS.c.user_key) for row in page]


def passkeys_of(session: Session, user_keys: Sequence[int]) -> list[dict[str, Any]]:
    """The passkeys of these people (``ix_passkeys_user``)."""
    if not user_keys:
        return []
    return _rows(session, select(_PASSKEYS).where(_PASSKEYS.c.user_key.in_(user_keys)))


def keys_made_for_people_and_services(session: Session) -> Iterator[list[dict[str, Any]]]:
    """The person and service keys (a job's key does not outlive its job), whole rows, by key."""
    return _paged(session, _KEYS, _KEYS.c.key_key, _KEYS.c.kind.in_(('person', 'service')))


def audit_page(
    session: Session, *, lower: dt.datetime | None, after: tuple[dt.datetime, int] | None
) -> list[dict[str, Any]]:
    """The next page of the live audit log, oldest first, from ``lower`` (``ix_audit_events_at``, backwards)."""
    statement = select(_AUDIT).order_by(_AUDIT.c.at, _AUDIT.c.event_key).limit(PAGE)
    if after is not None:
        at, event_key = after
        statement = statement.where(
            _AUDIT.c.at >= at, or_(_AUDIT.c.at > at, _AUDIT.c.event_key > event_key)
        )
    elif lower is not None:
        statement = statement.where(_AUDIT.c.at >= lower)
    return _rows(session, statement)


# --- the restored database (read) ---------------------------------------------------------------------------


def restored_people(session: Session) -> list[dict[str, Any]]:
    """Who the backup holds: key, public id, owner mark."""
    return _rows(session, select(_USERS.c.user_key, _USERS.c.id, _USERS.c.is_owner, _USERS.c.state))


def newest_audit_at(session: Session) -> dt.datetime | None:
    newest: dt.datetime | None = session.execute(select(func.max(_AUDIT.c.at))).scalar_one()
    return newest


def audit_ids_present(session: Session, ids: Sequence[uuid.UUID]) -> set[uuid.UUID]:
    """Which of these audit rows the restored table holds (``audit_events.id`` unique)."""
    return set(session.execute(select(_AUDIT.c.id).where(_AUDIT.c.id.in_(ids))).scalars())


def keys_present(session: Session, ids: Sequence[uuid.UUID]) -> dict[uuid.UUID, dt.datetime | None]:
    """Which of these keys the restored table holds, with when each was revoked (``api_keys.id`` unique)."""
    found = session.execute(select(_KEYS.c.id, _KEYS.c.revoked_at).where(_KEYS.c.id.in_(ids)))
    return {row.id: row.revoked_at for row in found}


def projects_present(session: Session, ids: Sequence[uuid.UUID]) -> set[uuid.UUID]:
    if not ids:
        return set()
    return set(
        session.execute(
            text('SELECT id FROM projects WHERE id = ANY(:ids)'), {'ids': list(ids)}
        ).scalars()
    )


# --- the restored database (write) --------------------------------------------------------------------------


def advance_sequences(session: Session) -> None:
    """Every identity sequence at or past its table's highest key, before a row is inserted."""
    for table, column in SEQUENCES:
        session.execute(text(_SEQUENCE_SQL.format(table=table, column=column)))  # nosec B608  constants only


def update_people(session: Session, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write the live values onto people the backup holds, each row holding ``b_key`` (the backup's key) and the
    columns to set."""
    statement = (
        update(_USERS).where(_USERS.c.user_key == bindparam('b_key')).values(updated_at=func.now())
    )
    for batch in _batches(rows):
        session.execute(statement, batch)


def insert_people(session: Session, rows: Sequence[Mapping[str, Any]]) -> dict[uuid.UUID, int]:
    """Add people the backup lacks (a new key each, from the identity); their public ids and keys."""
    made: dict[uuid.UUID, int] = {}
    for batch in _batches(rows):
        result = session.execute(
            insert(_USERS).returning(_USERS.c.id, _USERS.c.user_key, sort_by_parameter_order=True),
            batch,
        )
        made.update({row.id: row.user_key for row in result})
    return made


def set_created_by(session: Session, pairs: Sequence[Mapping[str, int]]) -> None:
    """``created_by_user_key`` of people just added, once the people it names exist (each pair: ``b_key``, ``by``)."""
    statement = (
        update(_USERS)
        .where(_USERS.c.user_key == bindparam('b_key'))
        .values(created_by_user_key=bindparam('by'))
    )
    for batch in _batches(pairs):
        session.execute(statement, batch)


def disable_people(session: Session, user_keys: Sequence[int]) -> int:
    """People only the backup holds stop being able to sign in (never the owner, never one already gone)."""
    if not user_keys:
        return 0
    result = session.execute(
        update(_USERS)
        .where(
            _USERS.c.user_key.in_(user_keys),
            ~_USERS.c.is_owner,
            _USERS.c.state.in_(('pending', 'active')),
        )
        .values(state='disabled', disabled_at=func.now(), updated_at=func.now())
    )
    return rows_affected(result)


def replace_passkeys(
    session: Session, user_keys: Sequence[int], rows: Sequence[Mapping[str, Any]]
) -> None:
    """The live passkeys stand in for the backup's, person by person."""
    if user_keys:
        session.execute(delete(_PASSKEYS).where(_PASSKEYS.c.user_key.in_(user_keys)))
    for batch in _batches(rows):
        session.execute(insert(_PASSKEYS), batch)


def insert_keys(session: Session, rows: Sequence[Mapping[str, Any]]) -> None:
    for batch in _batches(rows):
        session.execute(insert(_KEYS), batch)


def revoke_keys(session: Session, revocations: Sequence[Mapping[str, Any]]) -> None:
    """Revoke keys by public id at the moment the live database revoked them (each: ``b_id``, ``at``)."""
    statement = (
        update(_KEYS)
        .where(_KEYS.c.id == bindparam('b_id'), _KEYS.c.revoked_at.is_(None))
        .values(revoked_at=bindparam('at'))
    )
    for batch in _batches(revocations):
        session.execute(statement, batch)


def revoke_services_not_in(session: Session, live_ids: Sequence[uuid.UUID]) -> int:
    """A service key the live database does not hold is stale: the services read the live database's secrets
    (``ix_api_keys_service_live``)."""
    statement = update(_KEYS).where(_KEYS.c.kind == 'service', _KEYS.c.revoked_at.is_(None))
    if live_ids:
        statement = statement.where(~_KEYS.c.id.in_(live_ids))
    result = session.execute(statement.values(revoked_at=func.now()))
    return rows_affected(result)


def clear_auth_flows(session: Session) -> int:
    """Setup links and ceremonies of the backup's day are no use today."""
    return rows_affected(session.execute(delete(_FLOWS)))


def clear_connect_codes(session: Session) -> int:
    """A phone connect code of the backup's day may have been used or given up since."""
    return rows_affected(session.execute(delete(_CODES)))


def append_audit(session: Session, rows: Sequence[Mapping[str, Any]]) -> None:
    """Live audit rows the backup lacks, in order, each with a new ``event_key`` and its own ``at``."""
    for batch in _batches(rows):
        session.execute(insert(_AUDIT), batch)


# --- after the swap -----------------------------------------------------------------------------------------


def revoke_all_sessions(session: Session) -> int:
    return rows_affected(session.execute(REVOKE_SESSIONS_SQL))


def revoke_job_keys(session: Session) -> int:
    revoked = rows_affected(session.execute(REVOKE_JOB_KEYS_SQL))
    bump_accounts_revision_sync(session)
    return revoked


def append_restore_audit(session: Session, run_id: uuid.UUID, count: int) -> None:
    """The one ``session_revoked`` row of a restore: no person acted, so no actor and no subject."""
    session.execute(
        insert(_AUDIT).values(
            kind=RESTORE_AUDIT_KIND,
            outcome='ok',
            user_agent='',
            detail={'reason': 'restore', 'count': count, 'restore_id': str(run_id)},
        )
    )
