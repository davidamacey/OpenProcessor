"""Forgetting a person who left: no row of a share names them afterwards (chapter 15, lane L-UG).

The account deletion makes a person a tombstone; the database's trigger removes what they held and
``forget_user`` clears every other column that names them. Database tier (``-m db``, pending the wave run)."""

from __future__ import annotations

from typing import Any

import pytest
from _people import count, named
from _sharing_rows import bulk_photos, grant, library, partner

from src.db.base import Base
from src.services.accounts import deletion


def _naming_columns() -> list[tuple[str, str]]:
    """Every column of a sharing table that is a foreign key to ``users``, read from the models."""
    return [
        (table.name, fk.parent.name)
        for table in Base.metadata.sorted_tables
        if table.name in _SHARING_TABLES
        for fk in table.foreign_keys
        if fk.column.table.name == 'users'
    ]


_SHARING_TABLES = frozenset(
    {
        'album_shares', 'share_grants', 'share_grant_exits', 'share_links', 'share_activity',
        'share_contributions', 'partner_shares', 'user_groups', 'user_group_members',
        'notification_outbox', 'notification_prefs',
    }
)  # fmt: skip


@pytest.mark.db
@pytest.mark.asyncio
async def test_forget_user_leaves_no_row_of_a_share_that_names_the_person(
    super_conn: Any, bound_async_engine: Any
) -> None:
    lib = library(super_conn, 'ug-forget')
    leaving = named(super_conn, 'Leaving')
    keeper = named(super_conn, 'Keeper')
    photo = bulk_photos(super_conn, lib.project, 2)
    team = super_conn.execute(
        'INSERT INTO user_groups (owner_user_key, name) VALUES (%s, %s) RETURNING group_key',
        (leaving[0], 'Mine'),
    ).fetchone()[0]
    super_conn.execute('INSERT INTO user_group_members VALUES (%s, %s)', (team, keeper[0]))
    super_conn.execute('INSERT INTO user_group_members VALUES (%s, %s)', (team, leaving[0]))
    grant(super_conn, lib, user=leaving[0])
    super_conn.execute(
        'UPDATE share_grants SET created_by_user_key = %s WHERE share_key = %s',
        (leaving[0], lib.share),
    )
    super_conn.execute(
        'UPDATE album_shares SET created_by_user_key = %s WHERE share_key = %s',
        (leaving[0], lib.share),
    )
    super_conn.execute(
        'INSERT INTO share_contributions (share_key, photo_key, project_id, contributor_user_key) '
        'VALUES (%s, %s, %s, %s), (%s, %s, %s, %s)',
        (lib.share, photo[0], lib.project, leaving[0], lib.share, photo[1], lib.project, keeper[0]),
    )
    super_conn.execute(
        'INSERT INTO share_activity (project_id, share_key, kind, author_user_key, body) '
        "VALUES (%s, %s, 'comment', %s, 'hello')",
        (lib.project, lib.share, leaving[0]),
    )
    super_conn.execute(
        'INSERT INTO notification_prefs (user_key, kind, unsubscribe_hash) '
        "VALUES (%s, 'album_shared', sha256(convert_to(gen_random_uuid()::text, 'UTF8')))",
        (leaving[0],),
    )
    partner(super_conn, lib, leaving[0])
    named_before = sum(
        count(super_conn, f'SELECT count(*) FROM {t} WHERE {c} = %s', leaving[0])
        for t, c in _naming_columns()
    )
    assert named_before >= 6, named_before  # the rows arranged above all name the person
    super_conn.execute(
        "UPDATE users SET state = 'deleting', delete_after = now() WHERE user_key = %s",
        (leaving[0],),
    )
    report = deletion.DeleteReport()
    await deletion._tombstone(leaving[0], leaving[1], report)
    assert report.tombstoned == [leaving[1]]
    for table, column in _naming_columns():
        assert (
            count(super_conn, f'SELECT count(*) FROM {table} WHERE {column} = %s', leaving[0]) == 0
        ), (
            table,
            column,
        )
    # what belongs to someone else stays, as "a person who left"
    assert (
        count(
            super_conn, 'SELECT count(*) FROM share_contributions WHERE share_key = %s', lib.share
        )
        == 2
    )
    assert (
        count(super_conn, 'SELECT count(*) FROM share_activity WHERE share_key = %s', lib.share)
        == 1
    )
    assert (
        count(super_conn, 'SELECT count(*) FROM album_shares WHERE share_key = %s', lib.share) == 1
    )
    assert (
        count(super_conn, 'SELECT count(*) FROM user_group_members WHERE user_key = %s', keeper[0])
        == 0
    )
