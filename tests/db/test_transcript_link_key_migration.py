"""``0070_transcript_link_key``: the application role may store the OpenTranscribe link row, and the revision both
widens and narrows the closed key list of ``deployment_settings`` (pending the wave run: needs PostgreSQL 18).

Red without the revision: the sweep's write of ``opentranscribe_link`` was refused ``ck_deployment_settings_key``
on a live install. The write runs through ``put_deployment_setting``'s own statement as the application role under
row-level security; the migration test takes the revision away (its row goes with it) and applies it again.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import psycopg
import pytest
from _app_plan import as_app
from alembic import command

from scripts.db import migrate
from src.services.library.video.transcript_link import LINK_KEY


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

PREVIOUS = '0069_near_folds_fence'
INSERT = 'INSERT INTO deployment_settings (key, value, updated_by) VALUES (%s, %s::jsonb, %s)'


def _move(pg: PgDatabase, action: str, revision: str) -> None:
    engine = pg.engine('owner')
    with engine.connect() as conn:
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        cfg.attributes['settings'] = pg.settings
        getattr(command, action)(cfg, revision)
        conn.commit()
    engine.dispose()


def test_the_application_role_stores_the_link_row(pg: PgDatabase) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('DELETE FROM deployment_settings WHERE key = %s', (LINK_KEY,))
        with as_app(conn) as app:
            app.execute(INSERT, (LINK_KEY, json.dumps({'state': 'connected'}), 'system'))
            row = app.execute(
                'SELECT value, revision FROM deployment_settings WHERE key = %s', (LINK_KEY,)
            ).fetchone()
    assert row == ({'state': 'connected'}, 1)


def test_the_revision_widens_the_list_and_its_downgrade_deletes_the_row_and_narrows_it(
    pg: PgDatabase,
) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('DELETE FROM deployment_settings WHERE key = %s', (LINK_KEY,))
        conn.execute(INSERT, (LINK_KEY, '{}', 'system'))
    _move(pg, 'downgrade', PREVIOUS)
    try:
        with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
            kept = conn.execute(
                'SELECT count(*) FROM deployment_settings WHERE key = %s', (LINK_KEY,)
            ).fetchone()
            assert kept == (0,)
            with pytest.raises(psycopg.errors.CheckViolation, match='ck_deployment_settings_key'):
                conn.execute(INSERT, (LINK_KEY, '{}', 'system'))
    finally:
        _move(pg, 'upgrade', 'head')
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(INSERT, (LINK_KEY, '{}', 'system'))
        conn.execute('DELETE FROM deployment_settings WHERE key = %s', (LINK_KEY,))
