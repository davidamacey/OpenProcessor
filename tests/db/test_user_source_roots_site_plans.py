"""Plans of the source-root grants as the application role (needs PostgreSQL 18).

A person's grants are read by the primary key ``(user_key, root_name)`` (its leading column); the admin's count
by root groups the whole table by definition (at most one row per person and configured root). The statements run
as the system actor, as the admin route runs them.
"""

from __future__ import annotations

import pytest
from _site_plan import connect, run

from src.db.repos import user_source_roots


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

PEOPLE = 20_000


@pytest.fixture(scope='module')
def world(pg):
    with connect(pg) as conn:
        conn.execute(
            "INSERT INTO users (role, state) SELECT 'user', 'active' FROM generate_series(1, %s)",
            (PEOPLE,),
        )
        keys = [r[0] for r in conn.execute('SELECT user_key FROM users ORDER BY user_key')]
        conn.execute(
            "INSERT INTO user_source_roots (user_key, root_name) SELECT user_key, 'photos' FROM users "
            'WHERE user_key = ANY(%s)',
            (keys,),
        )
        conn.execute('ANALYZE user_source_roots')
        yield conn, keys[len(keys) // 2]


def test_the_grants_of_a_person_read_the_primary_key(world) -> None:
    conn, user = world
    found, plans = run(conn, None, lambda s: user_source_roots.granted_names(s, user))
    assert found == frozenset({'photos'})
    assert 'user_source_roots' in plans[0], plans[0]
    assert 'Seq Scan' not in plans[0], plans[0]


def test_the_admin_counts_the_holders_of_each_root(world) -> None:
    conn, _ = world
    found, plans = run(conn, None, user_source_roots.grant_counts)
    assert found == {'photos': PEOPLE + 1}  # every person, the install's owner among them
    assert 'user_source_roots' in plans[0], plans[0]


def test_replacing_grants_reads_the_person_then_deletes_and_inserts_by_key(world) -> None:
    conn, user = world
    (added, removed), plans = run(
        conn, None, lambda s: user_source_roots.replace_grants(s, user, {'archive'}, None)
    )
    assert (added, removed) == (['archive'], ['photos'])
    assert len(plans) == 3
    assert 'Delete on user_source_roots' in plans[1], plans[1]
    assert 'Insert on user_source_roots' in plans[2], plans[2]
