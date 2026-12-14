"""Rows of the account tables, written past row-level security as the superuser (chapter 13 tests).

A person, a session, a passkey and a key each get a random hash so rows never collide.
"""

from __future__ import annotations

import uuid
from typing import Any


_HASH = "sha256(convert_to(gen_random_uuid()::text, 'UTF8'))"


def person(
    conn: Any, *, email: str | None = None, state: str = 'active', role: str = 'user'
) -> int:
    """A person; returns ``user_key``. The email is made unique when none is given, except for a deleted
    person, who keeps none (``ck_users_deleted_clean``)."""
    if email is None and state != 'deleted':
        email = f'{uuid.uuid4().hex[:12]}@example.test'
    return conn.execute(
        'INSERT INTO users (email, role, state) VALUES (%s, %s, %s) RETURNING user_key',
        (email, role, state),
    ).fetchone()[0]


def owner_key(conn: Any) -> int:
    return conn.execute('SELECT user_key FROM users WHERE is_owner').fetchone()[0]


def session(conn: Any, user_key: int) -> int:
    return conn.execute(
        'INSERT INTO user_sessions (user_key, token_sha256, auth_method, idle_expires_at, expires_at) '
        f"SELECT %s, {_HASH}, 'password', now() + interval '1 day', now() + interval '2 days' "
        'RETURNING session_key',
        (user_key,),
    ).fetchone()[0]


def passkey(conn: Any, user_key: int) -> int:
    return conn.execute(
        'INSERT INTO passkeys (user_key, credential_id, public_key, sign_count, backup_eligible, '
        f"backed_up, name) SELECT %s, {_HASH}, {_HASH}, 0, false, false, 'laptop' RETURNING passkey_key",
        (user_key,),
    ).fetchone()[0]


def api_key(conn: Any, user_key: int) -> int:
    return conn.execute(
        'INSERT INTO api_keys (kind, user_key, name, prefix, secret_sha256, scopes) '
        f"SELECT 'person', %s, 'script', 'abcd1234', {_HASH}, ARRAY['library.read'] "
        'RETURNING key_key',
        (user_key,),
    ).fetchone()[0]


def job_key(conn: Any, user_key: int) -> int:
    """A job's short-lived key of a person (it always expires; ``ck_api_keys_job_expires``)."""
    return conn.execute(
        'INSERT INTO api_keys (kind, user_key, job_id, name, prefix, secret_sha256, scopes, expires_at) '
        f"SELECT 'job', %s, gen_random_uuid(), 'job', 'abcd1234', {_HASH}, ARRAY['library.read'], "
        "now() + interval '1 hour' RETURNING key_key",
        (user_key,),
    ).fetchone()[0]


def member(conn: Any, project: uuid.UUID, user_key: int) -> None:
    conn.execute(
        "INSERT INTO project_members (project_id, user_key, role) VALUES (%s, %s, 'owner')",
        (project, user_key),
    )
