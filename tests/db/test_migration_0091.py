"""``0091_box_state_text_key`` on an install at ``0090_export_template_kind``, up and down (pending the wave run: needs
PostgreSQL 18).

Upgraded, every plate box of ``box_state`` holds the look-alike key of its stored fold, a box with no fold holds none,
``text_fold`` is as it was, the index is valid and is on the column, and a write of the fold moves the key. The
downgrade puts the expression index of 0081 back and drops the column.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _item_read_support import new_project, seed_items
from alembic import command

from scripts.db import migrate
from src.domain.region_text import lookalike_key


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

PREVIOUS = '0090_export_template_kind'
FOLDS = ['ABD123', 'QOD0SZ', 'XYZ789']
INDEX = 'ix_box_state_text_key'


def _move(pg: PgDatabase, revision: str, *, down: bool) -> None:
    engine = pg.engine('owner')
    with engine.connect() as conn:
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        (command.downgrade if down else command.upgrade)(cfg, revision)
        conn.commit()
    engine.dispose()


def _index(conn: psycopg.Connection[Any]) -> tuple[Any, ...]:
    row = conn.execute(
        'SELECT pg_get_indexdef(i.indexrelid), i.indisvalid FROM pg_index i '
        'JOIN pg_class c ON c.oid = i.indexrelid WHERE c.relname = %s',
        (INDEX,),
    ).fetchone()
    assert row is not None
    return row


def _seed(pg: PgDatabase) -> uuid.UUID:
    """One item per fold of :data:`FOLDS` and one with no fold, a plate box on each."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = new_project(conn)
        seed_items(conn, project, rows=len(FOLDS) + 1)
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT item_key FROM item_state WHERE project_id = %s ORDER BY item_key',
                (project,),
            )
        ]
        for key, fold in zip(keys, [*FOLDS, None], strict=True):
            conn.execute(
                'INSERT INTO box_state (project_id, item_key, box_id, bbox, state, text_fold, ordinal) '
                "VALUES (%s, %s, 'b0', '{0.1,0.1,0.2,0.3}', 'accepted', %s, 0)",
                (project, key, fold),
            )
    return project


def test_the_key_is_stored_for_every_fold_and_the_index_is_on_the_column(pg: PgDatabase) -> None:
    project = _seed(pg)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        rows = conn.execute(
            'SELECT text_fold, text_key FROM box_state WHERE project_id = %s ORDER BY item_key',
            (project,),
        ).fetchall()
        assert rows == [(f, lookalike_key(f)) for f in FOLDS] + [(None, None)]
        definition, valid = _index(conn)
        assert valid
        assert '(project_id, text_key)' in definition
        assert 'WHERE (text_key IS NOT NULL)' in definition
        conn.execute("UPDATE box_state SET text_fold = 'AB8' WHERE text_fold = 'ABD123'")
        assert conn.execute(
            "SELECT text_key FROM box_state WHERE text_fold = 'AB8'"
        ).fetchone() == (lookalike_key('AB8'),)


def test_the_downgrade_restores_the_expression_index_and_drops_the_column_and_the_upgrade_returns_them(
    pg_own: PgDatabase,
) -> None:
    project = _seed(pg_own)
    _move(pg_own, PREVIOUS, down=True)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        assert conn.execute(
            "SELECT count(*) FROM information_schema.columns WHERE table_name = 'box_state' "
            "AND column_name = 'text_key'"
        ).fetchone() == (0,)
        definition, valid = _index(conn)
        assert valid
        assert 'txt.lookalike_key(text_fold)' in definition
        assert conn.execute(
            'SELECT count(*) FROM box_state WHERE project_id = %s', (project,)
        ).fetchone() == (len(FOLDS) + 1,)
    _move(pg_own, 'head', down=False)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        rows = conn.execute(
            'SELECT text_fold, text_key FROM box_state WHERE project_id = %s ORDER BY item_key',
            (project,),
        ).fetchall()
        assert rows == [(f, lookalike_key(f)) for f in FOLDS] + [(None, None)]
        assert '(project_id, text_key)' in _index(conn)[0]
