"""Plans of the stored interface preferences of a person as the application role (needs PostgreSQL 18).

The document is a column of the person's ``users`` row: read, locked and replaced by the primary key
``user_key`` among 100,000 other people.
"""

from __future__ import annotations

import pytest
from _site_plan import assert_plan, connect, reads_by_index, run

from src.db.repos import ui_preferences


pytestmark = pytest.mark.db

PEOPLE = 100_000


@pytest.fixture(scope='module')
def world(pg):
    with connect(pg) as conn:
        conn.execute(
            "INSERT INTO users (role, state) SELECT 'user', 'active' FROM generate_series(1, %s)",
            (PEOPLE,),
        )
        conn.execute('ANALYZE users')
        user = conn.execute(
            'SELECT user_key FROM users ORDER BY user_key OFFSET %s LIMIT 1', (PEOPLE // 2,)
        ).fetchone()[0]
        yield conn, user


@pytest.mark.parametrize('lock', [False, True])
def test_the_document_is_read_by_the_person_key(world, lock) -> None:
    conn, user = world
    found, plans = run(
        conn, None, lambda s: ui_preferences.read(s, user, for_update=lock), actor=user
    )
    assert found is not None
    reads_by_index(plans[0], 'users')


def test_the_document_is_replaced_by_the_person_key(world) -> None:
    conn, user = world
    _, plans = run(
        conn, None, lambda s: ui_preferences.write(s, user, {'theme': 'dark'}), actor=user
    )
    reads_by_index(plans[0], 'users')
    assert_plan(plans[0], never_scanned=('users',))
