"""The revisions on a real PostgreSQL: upgrade, drift check, downgrade and one head."""

from __future__ import annotations

import uuid

import pytest
from _schema_head import HEAD
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, inspect, text

from scripts.db import migrate
from src.db.base import Base


pytestmark = pytest.mark.db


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


def test_0022_op_simple_ignores_accents_in_a_document_and_in_a_query(pg) -> None:
    """``op_simple`` finds an accented word by its plain spelling and the other way round; ``simple`` does not."""
    from fixtures.job_rows import sql

    probe = "SELECT to_tsvector('{doc}', '{text}') @@ websearch_to_tsquery('{doc}', '{query}')"
    for text_, query in (
        ('São Paulo', 'sao paulo'),
        ('Sao Paulo', 'SÃO'),
        ('Zürich-Mitte', 'zurich'),
    ):
        assert sql(pg, probe.format(doc='op_simple', text=text_, query=query)) == [(True,)], (
            text_,
            query,
        )
    assert sql(pg, probe.format(doc='simple', text='São Paulo', query='sao')) == [(False,)]
    assert sql(pg, probe.format(doc='op_simple', text='São Paulo', query='sau')) == [(False,)]


def test_alembic_check_finds_no_difference_between_models_and_database(pg) -> None:
    from fixtures.job_rows import sql

    assert sql(pg, 'SELECT version_num FROM alembic_version') == [(HEAD,)]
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


def test_downgrading_0018a_restores_the_search_columns_of_stored_spaces(pg) -> None:
    """The restored ``index_role`` is NOT NULL and the old unique key holds, so a database that holds
    spaces when 0018a is downgraded gets every column filled with what the code derived before it
    (the index from the target, the box nested path from the field, the item state field); the
    upgrade then drops them again and renames a frame space that shares its item space's field."""
    from alembic import command
    from fixtures.job_rows import make_project, seed_default_spaces, sql

    project = make_project(pg)
    seed_default_spaces(pg, project)
    engine = pg.engine('owner')
    with engine.connect() as conn:
        conn.commit()
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, '0018_reads_cutover')
        conn.commit()
    engine.dispose()
    rows = sql(
        pg,
        'SELECT target, index_role, state_field, nested_path FROM embedding_spaces '
        'WHERE project_id = %s ORDER BY target',
        project,
    )
    assert rows == [
        ('box', 'items', None, 'region_box_embeddings'),
        ('frame', 'images', None, None),
        ('item', 'items', 'embedding_state', None),
    ]
    assert sql(
        pg,
        "SELECT count(*) FROM pg_constraint WHERE conrelid = 'embedding_spaces'::regclass "
        "AND conname IN ('ck_embedding_spaces_index_role', 'uq_embedding_spaces_vector_field')",
    ) == [(2,)]
    # the old key told an item and a frame space with one field apart by ``index_role``
    sql(
        pg,
        "UPDATE embedding_spaces SET vector_field = 'pe_embedding' "
        "WHERE project_id = %s AND target = 'frame'",
        project,
    )
    migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    assert sql(
        pg,
        'SELECT target, vector_field = vector_table FROM embedding_spaces '
        'WHERE project_id = %s ORDER BY target',
        project,
    ) == [('box', False), ('frame', True), ('item', False)]
    assert migrate.current(pg.settings) == HEAD


def test_0018b_builds_the_adopt_index_and_its_downgrade_drops_it(pg) -> None:
    """The census index is valid at head, gone one revision down, and back after the next upgrade."""
    from alembic import command
    from fixtures.job_rows import sql

    probe = (
        'SELECT i.indisvalid FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid '
        "WHERE c.relname = 'ix_item_state_adoptable'"
    )
    assert sql(pg, probe) == [(True,)]
    engine = pg.engine('owner')
    with engine.connect() as conn:
        conn.commit()
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, '0018a_embedding_space_columns')
        conn.commit()
    engine.dispose()
    assert sql(pg, probe) == []
    migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    assert sql(pg, probe) == [(True,)]
    assert migrate.current(pg.settings) == HEAD


def test_0018c_builds_the_rejected_region_index_and_its_downgrade_drops_it(pg) -> None:
    """The index is valid at head, gone one revision down, and back after the next upgrade."""
    from alembic import command
    from fixtures.job_rows import sql

    probe = (
        'SELECT i.indisvalid FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid '
        "WHERE c.relname = 'ix_item_state_region_rejected'"
    )
    assert sql(pg, probe) == [(True,)]
    engine = pg.engine('owner')
    with engine.connect() as conn:
        conn.commit()
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, '0018b_adoptable_index')
        conn.commit()
    engine.dispose()
    assert sql(pg, probe) == []
    migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    assert sql(pg, probe) == [(True,)]
    assert migrate.current(pg.settings) == HEAD


def test_0019i_builds_the_item_read_indexes_and_its_downgrade_drops_them(pg) -> None:
    """The five walk indexes are valid at head, gone one revision down, and back after the upgrade."""
    from alembic import command
    from fixtures.job_rows import sql

    probe = (
        'SELECT c.relname, i.indisvalid FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid '
        "WHERE c.relname IN ('ix_item_state_class_confidence', "
        "'ix_item_state_class_confidence_missing', 'ix_item_state_detector_class', "
        "'ix_item_state_detector_class_missing', 'ix_item_state_detector_confidence_missing') "
        'ORDER BY 1'
    )
    assert [row[1] for row in sql(pg, probe)] == [True] * 5
    engine = pg.engine('owner')
    with engine.connect() as conn:
        conn.commit()
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, '0019h_drop_core_globals')
        conn.commit()
    engine.dispose()
    assert sql(pg, probe) == []
    migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    assert [row[1] for row in sql(pg, probe)] == [True] * 5
    assert migrate.current(pg.settings) == HEAD


def test_0020_replaces_the_vote_tables_and_its_downgrade_restores_them_and_the_old_names(
    pg,
) -> None:
    """At head the two group tables and the two signal columns are gone and the trigger and the marker
    carry the new word; one revision down the tables and columns are back (empty) and the stored rows
    carry the old words; the upgrade renames them again and the five claim kinds are seeded."""
    from alembic import command
    from fixtures.job_rows import sql

    tables = (
        "SELECT tablename FROM pg_tables WHERE tablename IN ('region_text_consensus_groups', "
        "'region_text_consensus_members') ORDER BY 1"
    )
    signals = (
        "SELECT column_name FROM information_schema.columns WHERE table_name = 'photo_signals' "
        "AND column_name IN ('aesthetic', 'utility_class') ORDER BY 1"
    )
    kinds = (
        "SELECT count(*) FROM claim_kinds WHERE kind IN ('exclusion_forced', 'exclusion_released', "
        "'stack_pick_set', 'memory_state_set', 'memory_timeline_set')"
    )
    assert sql(pg, tables) == []
    assert sql(pg, signals) == []
    assert sql(pg, kinds) == [(5,)]
    project = uuid.uuid4()
    slug = f'vt-{project.hex[:8]}'
    sql(pg, 'INSERT INTO project_slugs (slug) VALUES (%s)', slug)
    sql(
        pg,
        'INSERT INTO projects (id, slug, display_name, status, storage_prefix, model_prefix, '
        "mlflow_experiment, created_by) VALUES (%s, %s, %s, 'active', %s, %s, %s, 'test')",
        project,
        slug,
        slug,
        f'projects/{slug}',
        f'{slug}__',
        slug,
    )
    sql(
        pg,
        "INSERT INTO project_state (project_id, key, value) VALUES (%s, 'region_text_vote_marker', '{}')",
        project,
    )
    sql(
        pg,
        'INSERT INTO region_text_runs (project_id, trigger, reader, reader_version, created_by) '
        "VALUES (%s, 'vote', 'rec', 'v1', 'test')",
        project,
    )
    engine = pg.engine('owner')
    with engine.connect() as conn:
        conn.commit()
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, '0019l_video_tracks_reader')
        conn.commit()
    engine.dispose()
    assert sql(pg, tables) == [
        ('region_text_consensus_groups',),
        ('region_text_consensus_members',),
    ]
    assert sql(pg, signals) == [('aesthetic',), ('utility_class',)]
    assert sql(pg, kinds) == [(0,)]
    assert sql(pg, "SELECT to_regclass('renders') IS NULL") == [(True,)]
    assert sql(pg, 'SELECT key FROM project_state WHERE project_id = %s', project) == [
        ('region_text_consensus_marker',)
    ]
    assert sql(pg, 'SELECT trigger FROM region_text_runs WHERE project_id = %s', project) == [
        ('consensus',)
    ]
    migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    assert sql(pg, tables) == []
    assert sql(pg, kinds) == [(5,)]
    assert sql(pg, 'SELECT key FROM project_state WHERE project_id = %s', project) == [
        ('region_text_vote_marker',)
    ]
    assert sql(pg, 'SELECT trigger FROM region_text_runs WHERE project_id = %s', project) == [
        ('vote',)
    ]
    assert migrate.current(pg.settings) == HEAD


def test_0019j_creates_the_country_shapes_and_its_downgrade_drops_them(pg) -> None:
    """The table holds a polygon per ring and the bounding-box GiST index is valid; one revision down
    both are gone, and the next upgrade brings them back."""
    from alembic import command
    from fixtures.job_rows import sql

    probe = (
        'SELECT i.indisvalid, pg_get_indexdef(i.indexrelid) FROM pg_index i '
        'JOIN pg_class c ON c.oid = i.indexrelid WHERE c.relname = '
        "'ix_geo_country_shapes_box'"
    )
    column = (
        "SELECT data_type FROM information_schema.columns WHERE table_name = 'geo_country_shapes' "
        "AND column_name = 'outline'"
    )
    [(valid, definition)] = sql(pg, probe)
    assert valid is True
    assert 'USING gist (box(outline))' in definition
    assert sql(pg, column) == [('polygon',)]
    engine = pg.engine('owner')
    with engine.connect() as conn:
        conn.commit()
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, '0019i_item_read_indexes')
        conn.commit()
    engine.dispose()
    assert sql(pg, probe) == []
    assert sql(pg, column) == []
    migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    assert [row[0] for row in sql(pg, probe)] == [True]
    assert migrate.current(pg.settings) == HEAD


def test_0019k_adds_the_transient_counter_and_its_downgrade_drops_it(pg) -> None:
    """The counter is a NOT NULL integer that starts at 0 for a row that already exists; one
    revision down the column is gone, and the next upgrade brings it back."""
    from alembic import command
    from fixtures.job_rows import sql

    probe = (
        'SELECT data_type, is_nullable, column_default FROM information_schema.columns '
        "WHERE table_name = 'ingest_source_files' AND column_name = 'transient_attempts'"
    )
    assert sql(pg, probe) == [('integer', 'NO', '0')]
    engine = pg.engine('owner')
    with engine.connect() as conn:
        conn.commit()
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, '0019j_geo_country_shapes')
        conn.commit()
    engine.dispose()
    assert sql(pg, probe) == []
    migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    assert sql(pg, probe) == [('integer', 'NO', '0')]
    assert migrate.current(pg.settings) == HEAD


def test_0019l_adds_the_nullable_tracks_reader_and_its_downgrade_drops_it(pg) -> None:
    """The column is nullable text with no default (a stored video has no version until its next
    read); one revision down it is gone, and the next upgrade brings it back."""
    from alembic import command
    from fixtures.job_rows import sql

    probe = (
        'SELECT data_type, is_nullable, column_default FROM information_schema.columns '
        "WHERE table_name = 'library_videos' AND column_name = 'tracks_reader'"
    )
    assert sql(pg, probe) == [('text', 'YES', None)]
    engine = pg.engine('owner')
    with engine.connect() as conn:
        conn.commit()
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, '0019k_ingest_transient_attempts')
        conn.commit()
    engine.dispose()
    assert sql(pg, probe) == []
    migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    assert sql(pg, probe) == [('text', 'YES', None)]
    assert migrate.current(pg.settings) == HEAD


def test_0019a_backfills_the_machine_name_and_its_downgrade_drops_it(pg) -> None:
    """One revision down the column is gone; a machine entity stored there gets its stored name as
    ``machine_name`` on the way up, a person's entity gets none."""
    from alembic import command
    from fixtures.job_rows import sql

    probe = (
        'SELECT count(*) FROM information_schema.columns '
        "WHERE table_name = 'entities' AND column_name = 'machine_name'"
    )
    assert sql(pg, probe) == [(1,)]
    engine = pg.engine('owner')
    with engine.connect() as conn:
        conn.commit()
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, '0019_library')
        conn.commit()
    engine.dispose()
    assert sql(pg, probe) == [(0,)]
    project = uuid.uuid4()
    slug = f'mn-{project.hex[:8]}'
    sql(pg, 'INSERT INTO project_slugs (slug) VALUES (%s)', slug)
    sql(
        pg,
        'INSERT INTO projects (id, slug, display_name, status, storage_prefix, model_prefix, '
        "mlflow_experiment, created_by) VALUES (%s, %s, %s, 'active', %s, %s, %s, 'test')",
        project,
        slug,
        slug,
        f'projects/{slug}',
        f'{slug}__',
        slug,
    )
    ((analyser,),) = sql(
        pg,
        "INSERT INTO analysers (kind, name, version, config_sha256) VALUES ('score', %s, 'v1', %s) "
        'RETURNING analyser_id',
        slug,
        uuid.uuid4().hex,
    )
    keys = {}
    for name, made_by in (('Vacation', analyser), ('Mine', None)):
        ((keys[name],),) = sql(
            pg,
            "INSERT INTO entities (project_id, kind, analyser_id) VALUES (%s, 'keyword', %s) "
            'RETURNING entity_key',
            project,
            made_by,
        )
        sql(
            pg,
            'INSERT INTO entity_state (entity_key, project_id, kind, name, name_key, path, state, '
            "revision, updated_at) VALUES (%s, %s, 'keyword', %s, %s, %s, 'active', 0, now())",
            keys[name],
            project,
            name,
            name.lower(),
            name,
        )
    migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    assert sql(
        pg,
        'SELECT entity_key, machine_name FROM entities WHERE project_id = %s ORDER BY entity_key',
        project,
    ) == [(keys['Vacation'], 'Vacation'), (keys['Mine'], None)]
    assert migrate.current(pg.settings) == HEAD
