"""``0069_near_folds_fence`` puts the fenced body of ``txt.near_folds`` on a database that is already at 0065 or later
(pending the wave run: needs PostgreSQL 18).

A database made at the head has the body of ``src/db/sql/txt_search.sql``, so the install the revision is for is
made here: the function is put back as revision 0065 first left it (the same text without the ``OFFSET 0`` fence),
the revision is taken away and applied again by Alembic, and the installed body must be the file's.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import psycopg
import pytest
from alembic import command

from scripts.db import migrate
from src.db.migrations.schema_0011 import txt_search
from src.db.roles import TEXT_OWNER


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

PREVIOUS = '0068_plate_line_search'
FENCE = re.compile(r'\n\s*OFFSET 0\) AS m')
FENCE_COMMENT = re.compile(r'  -- OFFSET 0 keeps.*?at any cost setting\.\n', re.S)


def _near_folds_statement() -> str:
    (found,) = [
        s
        for s in txt_search.statements('functions')
        if s.startswith('CREATE OR REPLACE FUNCTION txt.near_folds(')
    ]
    return found


def _installed(conn: psycopg.Connection) -> str:
    row = conn.execute(
        "SELECT prosrc FROM pg_proc WHERE proname = 'near_folds' AND pronamespace = 'txt'::regnamespace"
    ).fetchone()
    assert row is not None
    return str(row[0])


def _body(statement: str) -> str:
    match = re.match(r'.*?\$f\$(.*)\$f\$$', statement, re.S)
    assert match is not None
    return match.group(1)


def _move(pg: PgDatabase, action: str, revision: str) -> None:
    engine = pg.engine('owner')
    with engine.connect() as conn:
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        cfg.attributes['settings'] = pg.settings
        getattr(command, action)(cfg, revision)
        conn.commit()
    engine.dispose()


def test_an_install_at_0065_gets_the_fenced_body_from_0069(pg: PgDatabase) -> None:
    unfenced = FENCE_COMMENT.sub('', FENCE.sub(') AS m', _near_folds_statement()))
    assert unfenced != _near_folds_statement(), 'the file holds the fence'
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(f'SET ROLE {TEXT_OWNER}')
        conn.execute(unfenced)
        conn.execute('RESET ROLE')
        assert not FENCE.search(_installed(conn))
    _move(pg, 'downgrade', PREVIOUS)
    _move(pg, 'upgrade', 'head')
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        installed = _installed(conn)
        assert FENCE.search(installed)
        assert installed == _body(_near_folds_statement())
