"""``0107_model_purpose`` on a real database: the two columns come and go, and a row from before holds neither
(database tier, needs PostgreSQL 18)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import psycopg
import pytest
from alembic import command
from sqlalchemy import inspect

from scripts.db import migrate


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

PREVIOUS = '0106_face_traits_stage'
ADDED = {'purpose', 'source_sha256'}


def _move(pg: PgDatabase, revision: str, *, down: bool) -> None:
    engine = pg.engine('owner')
    with engine.connect() as conn:
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        (command.downgrade if down else command.upgrade)(cfg, revision)
        conn.commit()
    engine.dispose()


def _added(pg: PgDatabase) -> dict[str, bool]:
    with pg.engine('owner').connect() as conn:
        return {
            column['name']: column['nullable']
            for column in inspect(conn).get_columns('models')
            if column['name'] in ADDED
        }


def test_the_columns_come_and_go_and_an_earlier_row_holds_neither(pg: PgDatabase) -> None:
    assert _added(pg) == dict.fromkeys(ADDED, True)

    _move(pg, PREVIOUS, down=True)
    assert _added(pg) == {}
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO models (name, version, origin, family, task, labels, artifact_storage_key, '
            "created_by) VALUES ('earlier', 1, 'uploaded', 'yolo', 'detect', ARRAY['a'], 'models/e', 't')"
        )

    _move(pg, 'head', down=False)
    assert _added(pg) == dict.fromkeys(ADDED, True)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        assert conn.execute(
            "SELECT purpose, source_sha256 FROM models WHERE name = 'earlier'"
        ).fetchone() == (None, None)
