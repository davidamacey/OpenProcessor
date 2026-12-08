"""``0054_vchord_indexes`` on an install at ``0053_autovacuum_tuning``, up and down (pending the wave run).

The installed state is the head with ``0054`` taken away by Alembic's downgrade, then a space's table given the
HNSW index the code before 0054 built (``hv_*``, from the revision's frozen statement) and every spec read back
as revision 0014's HNSW body, so a downgrade that did not restore the old state cannot make the test pass.
Upgraded, the table holds one valid ``vchordrq`` index under the live name (no HNSW, no staging leftover), the
spec validates as the product's, sized from the row estimate, and a table that had no index gets none (its
build job makes it). Down again, the HNSW index is back and the vchordrq one gone.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from alembic import command
from alembic.script import ScriptDirectory

from scripts.db import migrate
from src.db.migrations.schema_0054 import changes
from src.db.vector_names import index_name
from src.domain import vector_index
from src.domain.embedding_spaces import VectorIndexSpec


if TYPE_CHECKING:
    from _vector_world import World
    from fixtures.postgres import PgDatabase


pytest_plugins = ['_vector_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

PREVIOUS = '0053_autovacuum_tuning'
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


def _indexes(conn: psycopg.Connection[Any], table: str) -> dict[str, tuple[str, bool]]:
    rows = conn.execute(
        'SELECT c.relname, pg_get_indexdef(i.indexrelid), i.indisvalid FROM pg_index i '
        'JOIN pg_class c ON c.oid = i.indexrelid WHERE i.indrelid = to_regclass(%s) '
        'AND NOT i.indisprimary',
        (table,),
    ).fetchall()
    return {name: (definition, valid) for name, definition, valid in rows}


def _specs(conn: psycopg.Connection[Any], project: Any) -> list[dict[str, Any]]:
    rows = conn.execute(
        'SELECT vector_index FROM embedding_spaces WHERE project_id = %s', (project,)
    ).fetchall()
    return [r[0] for r in rows]


_MODE_CHECK = 'SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = %s'


def _one(conn: psycopg.Connection[Any], query: str, value: Any) -> Any:
    row = conn.execute(query, (value,)).fetchone()
    assert row is not None
    return row[0]


def _as_vector(pg: PgDatabase, statement: str) -> None:
    with psycopg.connect(
        psycopg.conninfo.make_conninfo(
            host=pg.server.host,
            port=pg.server.port,
            dbname=pg.settings.name,
            user=pg.settings.user('vector'),
            password=pg.passwords['vector'],
        ),
        autocommit=True,
    ) as conn:
        conn.execute(statement)


def test_the_upgrade_swaps_hnsw_for_vchordrq_and_the_downgrade_swaps_it_back(
    pg: PgDatabase, scratch_world: World
) -> None:
    item = scratch_world.item_space.vector_table
    box = scratch_world.box_space.vector_table
    _downgrade_to(pg, PREVIOUS)
    _as_vector(pg, changes.create_hnsw(item))
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        assert all(s == changes.HNSW_SPEC for s in _specs(conn, scratch_world.project))
        assert list(_indexes(conn, item)) == [changes.index_name(item, 'hv')]
        conn.execute(f'ANALYZE {item}')
        rows = int(_one(conn, 'SELECT reltuples FROM pg_class WHERE oid = to_regclass(%s)', item))
        assert "'relist'" not in _one(conn, _MODE_CHECK, changes.MODE_CHECK)

    migrate.upgrade(pg.settings, super_user=pg.server.super_user)

    assert migrate.current(pg.settings) == HEAD
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        found = _indexes(conn, item)
        assert list(found) == [index_name(item)]
        definition, valid = found[index_name(item)]
        assert valid
        assert 'USING vchordrq (embedding halfvec_cosine_ops)' in definition
        assert f'lists = [{vector_index.target_lists(rows)}]' in definition
        assert _indexes(conn, box) == {}
        for spec in _specs(conn, scratch_world.project):
            assert VectorIndexSpec.model_validate(spec).method == 'vchordrq'
        assert "'relist'" in _one(conn, _MODE_CHECK, changes.MODE_CHECK)

    _downgrade_to(pg, PREVIOUS)

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        found = _indexes(conn, item)
        assert list(found) == [changes.index_name(item, 'hv')]
        assert (
            'USING hnsw (embedding halfvec_cosine_ops)' in found[changes.index_name(item, 'hv')][0]
        )
        assert all(s == changes.HNSW_SPEC for s in _specs(conn, scratch_world.project))

    migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    assert migrate.current(pg.settings) == HEAD
