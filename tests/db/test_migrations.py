"""The revisions on a real PostgreSQL: upgrade, drift check, downgrade and one head."""

from __future__ import annotations

import pytest
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, inspect, text

from scripts.db import migrate
from src.db.base import Base


pytestmark = pytest.mark.db

HEAD = '0018_reads_cutover'


def test_there_is_exactly_one_head() -> None:
    heads = ScriptDirectory.from_config(migrate.alembic_config()).get_heads()
    assert heads == [HEAD]


def test_upgrade_head_creates_every_modelled_table(pg) -> None:
    with pg.engine('owner').connect() as conn:
        tables = set(inspect(conn).get_table_names())
    assert set(Base.metadata.tables) <= tables
    assert migrate.current(pg.settings) == HEAD


def test_no_project_owns_a_search_index_after_the_upgrade(pg) -> None:
    """``0018``: the index registry, the projection outbox and the prefix column are gone."""
    with pg.engine('owner').connect() as conn:
        tables = set(inspect(conn).get_table_names())
        columns = {c['name'] for c in inspect(conn).get_columns('projects')}
    assert not {'project_indexes', 'search_projection_tasks'} & tables
    assert 'index_prefix' not in columns


def test_alembic_check_finds_no_difference_between_models_and_database(pg) -> None:
    migrate.check(pg.settings)


def test_downgrade_to_base_then_upgrade_again(pg) -> None:
    from alembic import command

    engine = pg.engine('owner')
    cfg = migrate.alembic_config()
    with engine.connect() as conn:
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, 'base')
        conn.commit()
        left = set(inspect(conn).get_table_names()) - {'alembic_version'}
        functions = conn.execute(
            text(
                "SELECT proname FROM pg_proc WHERE proname LIKE 'op\\_%' OR proname LIKE 'jobs\\_%'"
            )
        ).all()
        assert not left
        assert not functions
    engine.dispose()
    # The runner upgrades again and re-applies the application role's grants.
    migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    with pg.engine('owner').connect() as conn:
        assert set(Base.metadata.tables) <= set(inspect(conn).get_table_names())


def test_downgrade_to_0001_then_upgrade_again(pg) -> None:
    from alembic import command

    engine = pg.engine('owner')
    cfg = migrate.alembic_config()
    with engine.connect() as conn:
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, '0001_control_plane')
        conn.commit()
        tables = set(inspect(conn).get_table_names())
        assert 'cluster_partitions' not in tables
        assert 'jobs' in tables
        functions = {
            r[0]
            for r in conn.execute(
                text("SELECT proname FROM pg_proc WHERE proname ~ '^(cluster|embedding)_'")
            )
        }
        assert not functions
    engine.dispose()
    migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    assert migrate.current(pg.settings) == HEAD
    migrate.check(pg.settings)


def test_a_second_upgrade_changes_nothing(pg) -> None:
    migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    assert migrate.current(pg.settings) == HEAD
    engine = create_engine(pg.url('super'))
    with engine.connect() as conn:
        assert conn.execute(text('SELECT count(*) FROM alembic_version')).scalar_one() == 1
    engine.dispose()


_GROUPS_RUN_DEF = (
    'SELECT indexdef, indisvalid FROM pg_indexes JOIN pg_class c ON c.relname = indexname '
    "JOIN pg_index i ON i.indexrelid = c.oid WHERE indexname = 'ix_near_dup_groups_run'"
)


def test_the_group_page_index_gains_the_lineage_column_and_downgrade_removes_it(pg) -> None:
    """0017d rebuilds ``ix_near_dup_groups_run`` with CONCURRENTLY under its old name (a valid index
    at every point: the old name is only dropped once the new one is built)."""
    from alembic import command

    engine = pg.engine('owner')
    with engine.connect() as conn:
        definition, valid = conn.execute(text(_GROUPS_RUN_DEF)).one()
        assert definition.endswith('(run_id, purpose, member_count DESC, lineage_id)'), definition
        assert valid
        conn.commit()  # the runner commits before Alembic starts: an open transaction is "external"
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, '0017c_combine_carried')
        conn.commit()
        definition, valid = conn.execute(text(_GROUPS_RUN_DEF)).one()
        assert definition.endswith('(run_id, purpose, member_count DESC)'), definition
        assert valid
        assert not conn.execute(
            text("SELECT 1 FROM pg_indexes WHERE indexname = 'ix_near_dup_groups_run_next'")
        ).all()
    engine.dispose()
    migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    with pg.engine('owner').connect() as conn:
        definition, valid = conn.execute(text(_GROUPS_RUN_DEF)).one()
        assert definition.endswith('lineage_id)'), definition
        assert valid


def test_downgrading_0018_gives_a_stored_project_the_prefix_its_index_names_were_built_from(
    pg,
) -> None:
    """The restored ``projects.index_prefix`` is NOT NULL, so a project that exists when 0018 is
    downgraded takes the prefix the code derived before 0018 (``OP_PROJECT_INDEX_PREFIX``, default
    ``op_prj_``), not an empty one; the upgrade then drops the column and keeps the project."""
    from alembic import command
    from fixtures.job_rows import make_project, sql

    project = make_project(pg)
    engine = pg.engine('owner')
    with engine.connect() as conn:
        conn.commit()
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, '0017f_held_back_index')
        conn.commit()
    engine.dispose()
    assert sql(pg, 'SELECT index_prefix FROM projects WHERE id = %s', project) == [('op_prj_',)]
    migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    assert sql(pg, 'SELECT count(*) FROM projects WHERE id = %s', project) == [(1,)]
    assert migrate.current(pg.settings) == HEAD
