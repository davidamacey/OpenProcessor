"""Rows of people for the sharing tests: a person with a display name, their public ids, a count."""

from __future__ import annotations

import uuid
from typing import Any

from _accounts_rows import person


def named(
    conn: Any, name: str, *, state: str = 'active', email: str | None = None
) -> tuple[int, uuid.UUID]:
    """A person with a display name; their key and public id."""
    key = person(conn, state=state, email=email)
    conn.execute('UPDATE users SET display_name = %s WHERE user_key = %s', (name, key))
    return key, conn.execute('SELECT id FROM users WHERE user_key = %s', (key,)).fetchone()[0]


def public_ids(*people: tuple[int, uuid.UUID]) -> list[str]:
    return [str(public_id) for _key, public_id in people]


def count(conn: Any, sql: str, *params: Any) -> int:
    return int(conn.execute(sql, params).fetchone()[0])
