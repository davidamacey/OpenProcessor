"""The statements of API keys: a person's list, count, create and revoke (A6), the libraries a key may be
limited to, a service's key and a job's keys (A7) (chapter 13).

A key holds the SHA-256 of its secret and the first eight characters of the key (``prefix``); no function
here ever sees a secret. The person-key functions take an ``AsyncSession`` and always filter on ``user_key``:
they run as the person (``credentials.person_tx``), so the account policies and the filter both keep one
person's keys from another's, and the plan tests (``tests/db/test_accounts_plans.py``) read each as the application
role. The two job statements take a synchronous ``Session``, because the job runtime and the reaper are.
None commits; the caller's transaction does.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from sqlalchemy import delete, func, insert, select, text, update

from src.db.models.accounts import ApiKey, ProjectMember
from src.db.models.projects import Project
from src.db.queries.keyset import SortKey, keyset_clause, order_by, sort_spec
from src.db.repos.accounts import PRUNE_BATCH
from src.db.repos.deployment_counters import bump_accounts_revision, bump_accounts_revision_sync
from src.domain.api_key_records import KeyRow, OwnedLibrary


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.orm import Session

PERSON_KEY_SORT = sort_spec(
    'api_keys_newest',
    [SortKey('k.created_at', 'timestamptz', 'desc')],
    tiebreak='k.key_key',
    tiebreak_kind='bigint',
)
"""The order of a person's list: ``ix_api_keys_user_created`` (user, created_at DESC, key_key DESC)."""

OWNED_LIBRARIES_LIMIT = 200
"""How many of a person's own libraries the key form offers (a person with more picks by id)."""


def _row(mapping: Any) -> KeyRow:
    return KeyRow(
        key_key=mapping['key_key'],
        id=mapping['id'],
        name=mapping['name'],
        prefix=mapping['prefix'],
        scopes=list(mapping['scopes']),
        project_id=mapping['project_id'],
        project_name=mapping['project_name'],
        created_at=mapping['created_at'],
        last_used_at=mapping['last_used_at'],
        expires_at=mapping['expires_at'],
        revoked_at=mapping['revoked_at'],
    )


_SELECT_KEY = """
SELECT k.key_key, k.id, k.name, k.prefix, k.scopes, k.project_id,
       (SELECT p.display_name FROM projects p WHERE p.id = k.project_id) AS project_name,
       k.created_at, k.last_used_at, k.expires_at, k.revoked_at, {sort_columns}
FROM api_keys k
"""
"""The page walks ``api_keys`` by its own index; the library's name is read by the primary key of ``projects``
for each row the page returns (a scalar subquery runs after the limit), not by a join that is planned over the
whole of ``projects`` before the page is cut."""


def person_keys_statement(
    user_key: int, *, after: Sequence[Any] | None, limit: int
) -> tuple[str, dict[str, Any]]:
    """A6: the SQL and parameters of a person's page of live keys, newest first, after the keyset
    ``after`` (``limit`` + 1 rows, so the caller can tell whether a next page exists). A function of its
    own so the plan test reads the statement the application runs."""
    clause = keyset_clause(PERSON_KEY_SORT, after)
    where = "k.user_key = :user_key AND k.kind = 'person' AND k.revoked_at IS NULL"
    if clause.sql:
        where += f' AND {clause.sql}'
    statement = (
        _SELECT_KEY.format(sort_columns=PERSON_KEY_SORT.select_list())
        + f'WHERE {where} {order_by(PERSON_KEY_SORT)} LIMIT :limit'
    )
    return statement, {'user_key': user_key, 'limit': limit + 1, **clause.params}


async def list_person_keys(
    session: AsyncSession, user_key: int, *, after: Sequence[Any] | None, limit: int
) -> tuple[list[KeyRow], list[Any]]:
    """A6: one page of a person's live keys. Answers the rows and each row's sort values."""
    statement, params = person_keys_statement(user_key, after=after, limit=limit)
    mappings = (await session.execute(text(statement), params)).mappings().all()
    return [_row(m) for m in mappings], list(mappings)


async def count_person_keys(session: AsyncSession, user_key: int) -> int:
    """How many live keys a person holds (A6's partial index)."""
    result = await session.execute(
        select(func.count())
        .select_from(ApiKey)
        .where(ApiKey.user_key == user_key, ApiKey.kind == 'person', ApiKey.revoked_at.is_(None))
    )
    return int(result.scalar_one())


async def owned_libraries(session: AsyncSession, user_key: int) -> list[OwnedLibrary]:
    """A4's index: the libraries and workspaces the person owns, newest id first, at most
    ``OWNED_LIBRARIES_LIMIT``."""
    rows = await session.execute(
        select(Project.id, Project.display_name)
        .join(ProjectMember, ProjectMember.project_id == Project.id)
        .where(
            ProjectMember.user_key == user_key,
            ProjectMember.role == 'owner',
            Project.status != 'deleting',
        )
        .order_by(ProjectMember.project_id.desc())
        .limit(OWNED_LIBRARIES_LIMIT)
    )
    return [OwnedLibrary(r.id, r.display_name) for r in rows]


async def owned_library(
    session: AsyncSession, user_key: int, project_id: uuid.UUID
) -> OwnedLibrary | None:
    """The library or workspace ``project_id`` when the person owns it (the primary key of
    ``project_members``), else ``None``."""
    row = (
        await session.execute(
            select(Project.id, Project.display_name)
            .join(ProjectMember, ProjectMember.project_id == Project.id)
            .where(
                ProjectMember.project_id == project_id,
                ProjectMember.user_key == user_key,
                ProjectMember.role == 'owner',
                Project.status != 'deleting',
            )
        )
    ).one_or_none()
    return None if row is None else OwnedLibrary(row.id, row.display_name)


async def insert_key(
    session: AsyncSession,
    *,
    kind: str,
    user_key: int | None,
    service_name: str | None,
    project_id: uuid.UUID | None,
    name: str,
    prefix: str,
    secret_sha256: bytes,
    scopes: Sequence[str],
    created_at: dt.datetime,
    expires_at: dt.datetime | None,
) -> tuple[int, uuid.UUID]:
    """Store a person's or a service's key; answers its internal key and public id."""
    result = await session.execute(
        insert(ApiKey)
        .values(
            kind=kind,
            user_key=user_key,
            service_name=service_name,
            project_id=project_id,
            name=name,
            prefix=prefix,
            secret_sha256=secret_sha256,
            scopes=list(scopes),
            created_at=created_at,
            expires_at=expires_at,
        )
        .returning(ApiKey.key_key, ApiKey.id)
    )
    row = result.one()
    return int(row[0]), row[1]


async def revoke_person_key(
    session: AsyncSession, user_key: int, key_id: uuid.UUID, now: dt.datetime
) -> uuid.UUID | None:
    """End a person's own key (``uq_api_keys_id``). Answers the key's library, or the nil uuid for a key of
    all libraries; ``None`` when the person has no such live key (it is another person's, already revoked
    or unknown: the three look the same)."""
    result = await session.execute(
        update(ApiKey)
        .where(
            ApiKey.id == key_id,
            ApiKey.user_key == user_key,
            ApiKey.kind == 'person',
            ApiKey.revoked_at.is_(None),
        )
        .values(revoked_at=now)
        .returning(ApiKey.project_id)
    )
    row = result.one_or_none()
    if row is None:
        return None
    await bump_accounts_revision(session)
    return row[0] if row[0] is not None else uuid.UUID(int=0)


async def revoke_live_service_keys(
    session: AsyncSession, service_name: str, now: dt.datetime
) -> list[uuid.UUID]:
    """End every live key of service ``service_name`` (``ix_api_keys_service_live``, a partial index on the
    live service keys by name): minting a new key retires the earlier ones, so a key whose file was lost
    never stays valid. Answers the public ids of the keys ended."""
    result = await session.execute(
        update(ApiKey)
        .where(
            ApiKey.kind == 'service',
            ApiKey.service_name == service_name,
            ApiKey.revoked_at.is_(None),
        )
        .values(revoked_at=now)
        .returning(ApiKey.id)
    )
    ended = list(result.scalars())
    if ended:
        await bump_accounts_revision(session)
    return ended


# --- a job's keys (synchronous: the job runtime and the reaper) -------------------------------


def insert_job_key(
    session: Session,
    *,
    user_key: int,
    job_id: uuid.UUID,
    project_id: uuid.UUID | None,
    name: str,
    prefix: str,
    secret_sha256: bytes,
    scopes: Sequence[str],
    created_at: dt.datetime,
    expires_at: dt.datetime,
) -> tuple[int, uuid.UUID]:
    """Store a job's key (it always expires); answers its internal key and public id."""
    row = session.execute(
        insert(ApiKey)
        .values(
            kind='job',
            user_key=user_key,
            job_id=job_id,
            project_id=project_id,
            name=name,
            prefix=prefix,
            secret_sha256=secret_sha256,
            scopes=list(scopes),
            created_at=created_at,
            expires_at=expires_at,
        )
        .returning(ApiKey.key_key, ApiKey.id)
    ).one()
    return int(row[0]), row[1]


def revoke_job_keys(session: Session, job_ids: Sequence[uuid.UUID], now: dt.datetime) -> int:
    """A7: end the live keys of these jobs (``ix_api_keys_job``). Answers how many were live."""
    if not job_ids:
        return 0
    result = session.execute(
        update(ApiKey)
        .where(
            ApiKey.job_id.in_(list(job_ids)),
            ApiKey.revoked_at.is_(None),
        )
        .values(revoked_at=now)
    )
    ended = int(result.rowcount)  # type: ignore[attr-defined]  # CursorResult.rowcount
    if ended:
        bump_accounts_revision_sync(session)
    return ended


def project_owner(session: Session, project_id: uuid.UUID) -> int | None:
    """The person who owns a project (``uq_project_members_owner``): whom a job nobody started acts as."""
    result = session.execute(
        select(ProjectMember.user_key).where(
            ProjectMember.project_id == project_id, ProjectMember.role == 'owner'
        )
    )
    return result.scalar_one_or_none()


async def delete_dead_job_keys(session: AsyncSession, before: dt.datetime) -> int:
    """Delete up to ``PRUNE_BATCH`` job keys that expired before ``before`` (``ix_api_keys_job_expiry``).
    A job key always has an expiry within ``JOB_KEY_MAX_TTL`` of its making, so one that expired long ago
    is dead whether it was revoked or ran out; the audit rows of a job's act are the record."""
    doomed = (
        select(ApiKey.key_key)
        .where(ApiKey.kind == 'job', ApiKey.expires_at < before)
        .limit(PRUNE_BATCH)
    )
    result: Any = await session.execute(delete(ApiKey).where(ApiKey.key_key.in_(doomed)))
    return int(result.rowcount)
