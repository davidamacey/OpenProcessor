"""``0057_vector_key_cover`` on an install at ``0056_playable_attempts``, up and down (pending the wave run).

The installed state is the head with ``0057`` taken away by Alembic's downgrade: every vector table's primary key
is ``subject_key`` alone, as the code before 0057 made it. Upgraded, each key carries ``project_id`` as a non-key
column under the same name, valid, still unique on ``subject_key`` alone, with no staging leftover, and a
duplicate key is still refused. Down again, the keys are ``subject_key`` alone. A table made by today's
``vector_ddl`` already has the covered key, so the upgrade leaves it as it is.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from alembic import command
from alembic.script import ScriptDirectory

from scripts.db import migrate


if TYPE_CHECKING:
    from _vector_world import World
    from fixtures.postgres import PgDatabase

pytest_plugins = ['_vector_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

PREVIOUS = '0056_playable_attempts'
HEAD = ScriptDirectory.from_config(migrate.alembic_config()).get_current_head()


def _downgrade_to(pg: PgDatabase, revision: str) -> None:
    engine = pg.engine('owner')
    with engine.connect() as conn:
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        cfg.attributes['settings'] = pg.settings
        command.downgrade(cfg, revision)
        conn.commit()
    engine.dispose()


def _keys(conn: psycopg.Connection[Any]) -> dict[str, tuple[str, str, bool, bool]]:
    """Each vector table's key: its name, its definition, whether it carries a non-key column, and valid."""
    rows = conn.execute(
        'SELECT c.relname, k.conname, pg_get_indexdef(x.indexrelid), x.indnatts > x.indnkeyatts, '
        'x.indisvalid FROM pg_constraint k JOIN pg_class c ON c.oid = k.conrelid '
        "JOIN pg_index x ON x.indexrelid = k.conindid WHERE c.relnamespace = 'vec'::regnamespace "
        "AND k.contype = 'p'"
    ).fetchall()
    return {
        table: (key, definition, covered, valid) for table, key, definition, covered, valid in rows
    }


def _staging_left(conn: psycopg.Connection[Any]) -> list[str]:
    rows = conn.execute(
        "SELECT relname FROM pg_class WHERE relnamespace = 'vec'::regnamespace AND relname LIKE 'kc\\_%%'"
    ).fetchall()
    return [r[0] for r in rows]


def test_the_upgrade_covers_every_vector_key_and_the_downgrade_takes_it_back(
    pg: PgDatabase, scratch_world: World
) -> None:
    item = scratch_world.item_space.vector_table.split('.', 1)[1]
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        made = _keys(conn)
    assert item in made
    assert all(
        covered for _, _, covered, _ in made.values()
    )  # today's vector_ddl makes the covered key

    _downgrade_to(pg, PREVIOUS)

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        plain = _keys(conn)
        assert set(plain) == set(made)
        for table, (key, definition, covered, valid) in plain.items():
            assert (key, covered, valid) == (made[table][0], False, True)
            assert definition.endswith('USING btree (subject_key)')
        assert _staging_left(conn) == []

    migrate.upgrade(pg.settings, super_user=pg.server.super_user)

    assert migrate.current(pg.settings) == HEAD
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        covered_now = _keys(conn)
        assert covered_now == made
        assert covered_now[item][1].endswith('USING btree (subject_key) INCLUDE (project_id)')
        assert _staging_left(conn) == []
        stored = conn.execute(f'SELECT subject_key, project_id FROM vec.{item} LIMIT 1').fetchone()  # nosec B608
        assert stored is not None
        with pytest.raises(psycopg.errors.UniqueViolation):
            conn.execute(
                f'INSERT INTO vec.{item} (subject_key, project_id, embedding) '  # nosec B608  test table
                f'SELECT subject_key, project_id, embedding FROM vec.{item} WHERE subject_key = %s',
                (stored[0],),
            )


def test_a_rerun_over_covered_keys_changes_nothing(pg: PgDatabase, scratch_world: World) -> None:
    """A failed upgrade is re-run: with the version set back to 0056 the revision runs again over keys that
    are covered already and leaves them as they are."""
    assert scratch_world.item_space.vector_table
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        before = _keys(conn)
        conn.execute('UPDATE alembic_version SET version_num = %s', (PREVIOUS,))
    migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    assert migrate.current(pg.settings) == HEAD
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        assert _keys(conn) == before
        assert _staging_left(conn) == []
