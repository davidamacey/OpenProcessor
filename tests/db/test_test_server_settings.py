"""The per-worker test server runs the settings of plan 5.1 (pending the wave smoke: needs PostgreSQL 18).

``SERVER_COMMAND`` (``tests/fixtures/postgres.py``) is checked offline; here the running server is asked.
A server named by ``OP_TEST_DATABASE_URL`` must be started with the same settings: the tier needs them.
"""

from __future__ import annotations

import psycopg
import pytest


pytestmark = pytest.mark.db

SCRAM_ONE_ITERATION = 'SCRAM-SHA-256$1:'


def test_the_server_logs_no_row_data_for_a_relation_created_in_its_transaction(pg) -> None:
    with psycopg.connect(pg.conninfo('super')) as conn:
        assert conn.execute('SHOW wal_level').fetchone() == ('minimal',)
        assert conn.execute('SHOW max_wal_senders').fetchone() == ('0',)


def test_the_roles_passwords_are_hashed_with_one_iteration(pg) -> None:
    """``scram_iterations`` applies only to passwords set after it: the roles of ``src.db.roles`` and the
    superuser, whom ``pg_server`` sets again."""
    with psycopg.connect(pg.conninfo('super')) as conn:
        verifiers: dict[str, str] = dict(
            conn.execute(
                'SELECT rolname, rolpassword FROM pg_authid WHERE rolname = ANY(%s)',
                ([pg.settings.user('app'), pg.server.super_user],),
            ).fetchall()
        )
    assert set(verifiers) == {pg.settings.user('app'), pg.server.super_user}
    for role, verifier in verifiers.items():
        assert verifier.startswith(SCRAM_ONE_ITERATION), role


def test_a_wrong_password_of_the_application_role_is_still_refused(pg) -> None:
    """The cheaper hash did not turn authentication off."""
    wrong = psycopg.conninfo.make_conninfo(pg.conninfo('app'), password='not-the-password')
    with pytest.raises(psycopg.OperationalError):
        psycopg.connect(wrong).close()
    with psycopg.connect(pg.conninfo('app')) as conn:
        assert conn.execute('SELECT 1').fetchone() == (1,)
