"""Revision 0004_privacy_purges: the counts-only purge record."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import psycopg
import pytest
from _site_plan import plan_of_call
from psycopg import errors

from src.db.repos import privacy_purges
from src.services.privacy_audit import record_purge


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db


@pytest.fixture
def conn(pg: PgDatabase):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as c:
        c.execute('DELETE FROM privacy_purges')
        yield c


def test_the_table_refuses_counts_that_are_not_numbers_or_flags(conn) -> None:
    ok = "INSERT INTO privacy_purges (kind, counts, actor, host) VALUES (%s, %s, 'a', 'h')"
    conn.execute(ok, ('faces', json.dumps({'face_docs': 3, 'index_deleted': True})))
    with pytest.raises(errors.CheckViolation):
        conn.execute(ok, ('faces', json.dumps({'name': 'Alice'})))
    with pytest.raises(errors.CheckViolation):
        conn.execute(ok, ('faces', json.dumps([1])))
    with pytest.raises(errors.CheckViolation):
        conn.execute(ok, ('other', '{}'))


@pytest.mark.asyncio
async def test_record_purge_writes_one_row(pg_env, bound_async_engine, conn) -> None:
    await record_purge('ocr', {'lines': 4})
    rows = conn.execute('SELECT kind, counts, actor, host FROM privacy_purges').fetchall()
    assert len(rows) == 1
    assert rows[0][0] == 'ocr'
    assert rows[0][1] == {'lines': 4}
    assert rows[0][2]
    assert rows[0][3]


def test_the_repo_refuses_a_non_numeric_count() -> None:
    with pytest.raises(ValueError, match='counts'):
        privacy_purges.check_counts({'face_docs': 'Alice'})


def test_a_purge_is_recorded_by_one_insert_that_reads_no_table(pg: PgDatabase) -> None:
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as plan_conn:
        plan = plan_of_call(
            plan_conn,
            lambda s: privacy_purges.record(s, 'faces', {'face_docs': 3}, actor='a', host='h'),
        )
    assert 'Insert on privacy_purges' in plan, plan
    assert 'Scan on' not in plan, plan
