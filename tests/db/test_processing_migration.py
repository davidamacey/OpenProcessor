"""``0073_project_processing``: the column of the processing choice, up and down.

The installed state is the fresh head with ``0073`` taken away by Alembic's downgrade. Upgraded, a row that
never stored a choice has NULL in the column (which reads as ``full``), no row changes, the catalogue equals a
fresh head's, and the downgrade drops only the column. The store on a real row is
``tests/db/test_processing_store.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from alembic import command
from fixtures.job_rows import make_project
from test_installed_catchup import CATALOGUE, catalogue

from scripts.db import migrate


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

PREVIOUS = '0072_model_suppression_settings'


def _downgrade_to(pg: PgDatabase, revision: str) -> None:
    engine = pg.engine('owner')
    with engine.connect() as conn:
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, revision)
        conn.commit()
    engine.dispose()


def _columns(conn: psycopg.Connection[Any]) -> list[str]:
    rows = conn.execute(
        'SELECT attname FROM pg_attribute WHERE attrelid = %s::regclass AND attnum > 0 '
        'AND NOT attisdropped ORDER BY attnum',
        ('project_settings',),
    ).fetchall()
    return [r[0] for r in rows]


def test_the_installed_shape_has_no_processing_column(pg_own: PgDatabase) -> None:
    _downgrade_to(pg_own, PREVIOUS)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        assert 'processing' not in _columns(conn)


def test_the_upgrade_adds_a_nullable_jsonb_column_and_changes_no_row(pg_own: PgDatabase) -> None:
    fresh = catalogue(pg_own)
    _downgrade_to(pg_own, PREVIOUS)
    project = make_project(pg_own)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            "INSERT INTO project_settings (project_id, updated_by, library) VALUES (%s, 'test', "
            '\'{"faces_enabled": false}\')',
            (project,),
        )
        before = _columns(conn)

    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)

    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        # the later revisions add their own columns after it (the video choice, the features), at the head
        # this upgrade reaches
        assert _columns(conn) == [*before, 'processing', 'video_processing', 'features']
        column = conn.execute(
            'SELECT data_type, is_nullable, column_default FROM information_schema.columns '
            "WHERE table_name = 'project_settings' AND column_name = 'processing'"
        ).fetchone()
        assert column == ('jsonb', 'YES', None)
        row = conn.execute(
            'SELECT processing, library, revision FROM project_settings WHERE project_id = %s',
            (project,),
        ).fetchone()
        assert row == (None, {'faces_enabled': False}, 1)
    after = catalogue(pg_own)
    for kind in CATALOGUE:
        assert sorted(set(fresh[kind]) ^ set(after[kind]), key=repr) == [], kind
    migrate.check(pg_own.settings)


def test_the_downgrade_drops_only_the_column(pg_own: PgDatabase) -> None:
    project = make_project(pg_own)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        full = _columns(conn)
        conn.execute(
            "INSERT INTO project_settings (project_id, updated_by) VALUES (%s, 'test')", (project,)
        )
    _downgrade_to(pg_own, PREVIOUS)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        # the columns of later revisions of the same table (0077, 0104) go with it
        assert _columns(conn) == [
            c for c in full if c not in ('processing', 'video_processing', 'features')
        ]
        assert conn.execute(
            'SELECT count(*) FROM project_settings WHERE project_id = %s', (project,)
        ).fetchone() == (1,)
    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)
