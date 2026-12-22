"""Revision 0019_library rendered to SQL with no database, against the hand-written plan.

The expectations are in ``tests/db/_library_plan.py`` (written from the lane card), never read from the
models or the migration. What only a server can answer (that the SQL runs, that the policies refuse, that
the models equal the database) is in ``tests/db/test_migrations.py`` and ``test_schema_matches_plan.py``.
"""

from __future__ import annotations

import importlib
import io
import re
from functools import cache
from pathlib import Path

import _camera_clock_plan as camera_clock
import _colour_plan as colour
import _erasure_redrive_plan as erasure_redrive
import _graph_schema_plan as graph
import _library9_plan as chapter9
import _library_plan as plan  # tests/db is put on the path by tests/storage/conftest.py
import _memories8_plan as chapter8
import _motion_plan as motion
import _phone2_plan as phone2
import _place_parents_plan as place_parents
import _playable_attempts_plan as playable_attempts
import _video_plan as chapter14
import _video_processing_plan as video_processing
import _video_start_offset_plan as video_start_offset
import pytest
from _released_names import as_released
from _storage_render import create_table_columns, create_tables, statements
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.base import Base
from src.db.models.analysis import ANALYSER_KINDS
from src.db.models.claims import ERASURE_SUBJECT_KINDS
from src.db.models.embeddings import SPACE_TARGETS
from src.db.models.library import (
    PLAYABLE_FAILURES,
    PLAYABLE_MODES,
    PLAYABLE_STATES,
    VIDEO_ROTATIONS,
    VIDEO_TRANSFERS,
)
from src.db.models.ops import PURGE_KINDS
from src.db.models.projects import PROJECT_KINDS
from src.domain.claim_kinds import KINDS


MODULE = 'src.db.migrations.versions.0019_library'
VERSIONS = Path('src/db/migrations/versions')


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return buffer.getvalue()


@cache
def upgrade_sql() -> str:
    return _render('upgrade')


@cache
def downgrade_sql() -> str:
    return _render('downgrade')


def test_the_revision_chains_on_a_revision_another_file_names() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0019_library'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision in named
    assert module.down_revision == '0018c_region_rejected_index'


def test_every_planned_table_is_created_once_with_its_columns_in_order() -> None:
    created = create_tables(upgrade_sql())
    assert sorted(created) == sorted(plan.TABLES)
    assert len(re.findall(r'^CREATE TABLE ', upgrade_sql(), flags=re.M)) == len(plan.TABLES)
    for table, columns in plan.COLUMNS.items():
        statement = created[table].split(' WITH (')[0]  # the storage clause follows the column list
        assert create_table_columns(statement) == list(columns), table


def test_the_models_have_the_planned_tables_and_columns() -> None:
    for table, columns in plan.COLUMNS.items():
        later = (
            *plan.later_columns(table),
            *chapter8.ADDED_COLUMNS.get(table, ()),
            *chapter9.ADDED_COLUMNS.get(table, ()),  # revision 0031 appends to some of these tables
            *chapter14.ADDED_COLUMNS.get(table, ()),  # and 0037 to several
            *motion.ADDED_COLUMNS.get(table, ()),  # and 0041 to the prepared copies
            *place_parents.ADDED_COLUMNS.get(table, ()),  # and 0043 to geo_places
            *colour.ADDED_COLUMNS.get(table, ()),  # and 0047 to the signals
            *phone2.ADDED_COLUMNS.get(table, ()),  # and 0048 to the capture
            *graph.ADDED_COLUMNS.get(table, ()),  # and 0051 to the events
            *playable_attempts.ADDED_COLUMNS.get(table, ()),  # and 0056 to the prepared copies
            *video_start_offset.ADDED_COLUMNS.get(table, ()),  # and 0061 to the videos
            *video_processing.ADDED_COLUMNS.get(table, ()),  # and 0077 to the videos
            *camera_clock.ADDED_COLUMNS.get(table, ()),  # and 0088 to the capture
            *erasure_redrive.ADDED_COLUMNS.get(table, ()),  # and 0108 to the erasure rows
        )
        dropped = (
            *chapter14.DROPPED_COLUMNS_0037B.get(
                table, ()
            ),  # 0037b drops a video's own id and trash
            *motion.DROPPED_COLUMNS.get(table, ()),  # 0041 re-keys the prepared copies
            *colour.DROPPED_COLUMNS.get(table, ()),  # 0047 moves the colours to their own table
        )
        expected = [c for c in (*columns, *later) if c not in dropped]
        modelled = [c.name for c in Base.metadata.tables[table].columns]
        if table in chapter14.MODEL_COLUMN_ORDER_FREE:  # the fact columns come from a mixin
            modelled, expected = sorted(modelled), sorted(expected)
        assert modelled == expected, table
    for table, added in plan.ADDED_COLUMNS.items():
        names = [
            c.name
            for c in Base.metadata.tables[table].columns
            if c.name
            not in (
                *chapter9.ADDED_COLUMNS.get(table, ()),
                *chapter14.ADDED_COLUMNS.get(table, ()),
                *motion.ADDED_COLUMNS.get(table, ()),
                *place_parents.ADDED_COLUMNS.get(table, ()),
                *colour.ADDED_COLUMNS.get(table, ()),
                *phone2.ADDED_COLUMNS.get(table, ()),
                *graph.ADDED_COLUMNS.get(table, ()),
                *camera_clock.ADDED_COLUMNS.get(table, ()),
                *erasure_redrive.ADDED_COLUMNS.get(table, ()),
            )
        ]
        assert names[-len(added) :] == list(added), table


def test_the_existing_tables_gain_exactly_the_planned_columns() -> None:
    sql = upgrade_sql()
    added: dict[str, list[str]] = {}
    for statement in re.findall(r'^ALTER TABLE (\w+) (ADD COLUMN [^;]*);', sql, flags=re.M):
        table, body = statement
        added.setdefault(table, []).extend(re.findall(r'ADD COLUMN (\w+) ', body))
    assert {t: tuple(c) for t, c in added.items()} == plan.ADDED_COLUMNS


@pytest.mark.parametrize('table', sorted(plan.TABLES - plan.UNPROTECTED))
def test_each_project_table_is_closed_by_row_level_security(table: str) -> None:
    sql = upgrade_sql()
    assert f'ALTER TABLE {table} ENABLE ROW LEVEL SECURITY' in sql
    assert f'ALTER TABLE {table} FORCE ROW LEVEL SECURITY' in sql
    expected = '(SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())'
    policy = re.search(
        rf'CREATE POLICY p_{table}_project ON {table} FOR ALL USING \((.*?)\) WITH CHECK \((.*?)\);',
        sql,
    )
    assert policy
    assert policy.group(1) == policy.group(2) == expected


def test_the_shared_reference_table_has_no_project_and_no_policy() -> None:
    sql = upgrade_sql()
    assert 'project_id' not in create_table_columns(create_tables(sql)['geo_places'])
    assert 'CREATE POLICY p_geo_places_project' not in sql
    assert 'ALTER TABLE geo_places ENABLE ROW LEVEL SECURITY' not in sql
    assert sorted(re.findall(r'CREATE POLICY p_(\w+)_project', sql)) == sorted(
        t for t in plan.TABLES if t not in plan.UNPROTECTED
    )


def _check_list(sql: str, table: str, name: str) -> tuple[str, ...]:
    found = re.findall(
        rf'ALTER TABLE {table} ADD CONSTRAINT {name} CHECK \(\w+ IN \(([^)]*)\)\)', sql
    )
    assert len(found) == 1, (table, name)
    return tuple(re.findall(r"'([^']*)'", found[0]))


MODEL_LISTS = {
    ('analysers', 'ck_analysers_kind'): ANALYSER_KINDS[
        :-4
    ],  # 0082 appends the two kinds of the video follow-up passes
    ('privacy_purges', 'ck_privacy_purges_kind'): PURGE_KINDS,
    ('erasure_jobs', 'ck_erasure_jobs_subject_kind'): ERASURE_SUBJECT_KINDS,
    ('embedding_spaces', 'ck_embedding_spaces_target'): SPACE_TARGETS,
    ('projects', 'ck_projects_kind'): PROJECT_KINDS,
}


# Values a later revision added to a closed list of 0019_library (0019h: the purge subjects).
LATER_VALUES = {
    ('erasure_jobs', 'ck_erasure_jobs_subject_kind'): ('faces_all', 'text_all'),
    # 0020: the analysers of the chapter-5 jobs and of the engine's signals branch
    ('analysers', 'ck_analysers_kind'): (
        'events',
        'memories',
        'exclusion_sweep',
        'text_vote',
        'meanings',
        'signals',
        # 0031: the analysers of drawn faces and of face regions read from files
        'face_drawn',
        'face_region_import',
        # 0037: the analysers of a video's analysis, face tracks, captions and highlight
        'video_analysis',
        'video_tracks',
        'video_captions',
        'video_highlight',
        'video_objects',
        'video_transcript',
        # 0051: the graph build's analyser
        'graph',
        # 0058: the library's plate reading (the boxes of vehicles, the reading of them)
        'plate_boxes',
        'plate_read',
    ),
    # 0037: a library's video-frame space
    # 0080: a video track's appearance vector (0037 reads the model's list, so its render has it too)
    ('embedding_spaces', 'ck_embedding_spaces_target'): ('video_frame', 'video_track'),
}


@pytest.mark.parametrize(('table', 'name'), sorted(plan.CLOSED_LISTS))
def test_each_closed_list_is_the_plans_and_the_models(table: str, name: str) -> None:
    expected = plan.CLOSED_LISTS[table, name]
    # 0019 renders the lists v0.7.0 shipped, frozen in the revision: the names it created, which 0076 renamed later
    assert _check_list(upgrade_sql(), table, name) == as_released(expected)
    assert MODEL_LISTS[table, name] == expected + LATER_VALUES.get((table, name), ())


TABLE_CHECK_MODEL_VALUES = {
    ('library_videos', 'ck_library_videos_transfer'): VIDEO_TRANSFERS,
    ('library_videos', 'ck_library_videos_rotation_deg'): VIDEO_ROTATIONS,
    ('video_playables', 'ck_video_playables_mode'): PLAYABLE_MODES,
    ('video_playables', 'ck_video_playables_state'): PLAYABLE_STATES,
    ('video_playables', 'ck_video_playables_failure'): PLAYABLE_FAILURES,
}


# 0037: a prepared video version of a hover preview or a saved clip (the render of 0019 keeps the old list)
LATER_TABLE_VALUES = {
    ('video_playables', 'ck_video_playables_mode'): ('preview', 'clip', 'analysis')
}


@pytest.mark.parametrize(('table', 'name'), sorted(plan.TABLE_CHECKS))
def test_each_check_inside_a_table_is_the_plans_and_the_models(table: str, name: str) -> None:
    expected = plan.TABLE_CHECKS[table, name]
    statement = create_tables(upgrade_sql())[table]
    found = re.search(rf'CONSTRAINT {name} CHECK \(([^\n]*?)\),?\n', statement)
    assert found, (table, name)
    values = re.findall(r"'([^']*)'", found.group(1)) or re.findall(r'\b\d+\b', found.group(1))
    assert tuple(type(expected[0])(v) for v in values) == expected
    assert TABLE_CHECK_MODEL_VALUES[table, name] == expected + LATER_TABLE_VALUES.get(
        (table, name), ()
    )
    assert name in plan.NAMED_CHECKS
    # a column that may be empty says so: its check lets a null through
    nullable = not name.endswith(('_mode', '_state'))
    assert ('IS NULL OR' in found.group(1)) == nullable


def test_the_video_columns_and_table_are_in_the_revision_and_the_closed_failure_list_is_a_set() -> (
    None
):
    columns = plan.COLUMNS
    for column in ('start_utc', 'end_utc', 'container', 'codec_string', 'audio_codec', 'bit_depth'):
        assert column in columns['library_videos']
    assert columns['library_videos'][-2:] == ('frame_rate', 'rotation_deg')
    assert columns['media_track_points'][-1] == 't_media_s'
    assert columns['video_playables'][0] == 'playable_key'


def test_the_analyser_kinds_keep_renditions_and_add_the_two_new_ones() -> None:
    kinds = plan.CLOSED_LISTS['analysers', 'ck_analysers_kind']
    assert {'renditions', 'face_grouping', 'geocoder'} <= set(kinds)
    assert len(kinds) == 18


def test_the_entity_edge_key_holds_the_analyser() -> None:
    assert re.search(
        r'DROP CONSTRAINT pk_entity_edges, ADD CONSTRAINT pk_entity_edges '
        r'PRIMARY KEY \(entity_key, subject_kind, subject_key, analyser_id\);',
        upgrade_sql(),
    )
    key = Base.metadata.tables['entity_edges'].primary_key.columns.keys()
    assert list(key) == ['entity_key', 'subject_kind', 'subject_key', 'analyser_id']


def test_every_planned_index_is_created_and_modelled() -> None:
    sql = upgrade_sql()
    created = set(re.findall(r'^CREATE INDEX (?:CONCURRENTLY )?(\w+) ', sql, flags=re.M))
    planned = plan.PARTIAL_INDEXES | plan.PLAIN_INDEXES
    assert created == planned
    modelled = {i.name for t in Base.metadata.tables.values() for i in t.indexes}
    # 0041 re-keys the prepared copies by photo: the 0019 index on the old key is gone from the models
    assert planned - motion.REPLACED_BY_REKEY['plain_indexes'] <= modelled
    assert not plan.DROPPED_INDEXES & modelled


def test_the_four_redundant_project_indexes_are_dropped() -> None:
    dropped = set(re.findall(r'^DROP INDEX (\w+);', upgrade_sql(), flags=re.M))
    assert dropped == plan.DROPPED_INDEXES


def test_the_indexes_of_filled_tables_are_built_concurrently_before_the_transaction_work() -> None:
    sql = upgrade_sql()
    concurrent = re.findall(r'^CREATE INDEX CONCURRENTLY (\w+) ', sql, flags=re.M)
    assert tuple(concurrent) == plan.CONCURRENT_INDEXES
    first_ddl = sql.index('ALTER TABLE projects ADD COLUMN')
    assert all(sql.index(f'CREATE INDEX CONCURRENTLY {n} ') < first_ddl for n in concurrent)
    # a failed build leaves an INVALID index: every build drops its own name first
    for name in concurrent:
        assert f'DROP INDEX CONCURRENTLY IF EXISTS {name};' in sql


def test_the_geo_and_state_location_indexes_use_the_same_point_expression() -> None:
    sql = upgrade_sql()
    assert 'ix_geo_places_point ON geo_places USING gist (point(lon, lat))' in sql
    assert re.search(
        r'ix_photo_state_location ON photo_state USING gist \(point\(lon, lat\)\) WHERE lat IS NOT NULL',
        sql,
    )


def test_the_month_view_adds_the_pending_kind_11_deltas_for_the_invoker() -> None:
    view = next(
        s for s in statements(upgrade_sql()) if s.startswith('CREATE VIEW sum_timeline_now')
    )
    assert 'security_invoker = true' in view
    assert 'FROM sum_timeline' in view
    assert 'FROM sum_deltas WHERE kind = 11' in view
    for column in ('project_id', 'bucket', 'vis', 'n'):
        assert column in view


def test_the_summary_table_is_stored_as_the_other_base_summaries() -> None:
    created = create_tables(upgrade_sql())['sum_timeline']
    assert 'PRIMARY KEY (project_id, bucket, vis)' in created
    assert 'fillfactor = 50' in upgrade_sql().split('CREATE TABLE sum_timeline')[1].split(';')[0]


def test_the_claim_kinds_of_the_catalogue_are_seeded_without_a_conflict() -> None:
    sql = upgrade_sql()
    insert = sql[sql.index('INSERT INTO claim_kinds') :].split(';')[0]
    assert 'ON CONFLICT (kind) DO NOTHING' in insert
    for kind in KINDS:
        assert f"'{kind.value}'" in insert


def test_the_downgrade_undoes_every_object_it_made() -> None:
    sql = downgrade_sql()
    dropped = re.findall(r'^DROP TABLE (\w+);', sql, flags=re.M)
    created = list(create_tables(upgrade_sql()))
    assert dropped == list(reversed(created))
    assert 'DROP VIEW sum_timeline_now;' in sql
    for index in plan.DROPPED_INDEXES:
        assert re.search(rf'CREATE INDEX {index} ON ', sql)
    for index in plan.CONCURRENT_INDEXES:
        assert f'DROP INDEX CONCURRENTLY IF EXISTS {index};' in sql
    assert 'ALTER TABLE projects DROP COLUMN reserved, DROP COLUMN kind;' in sql
    # the earlier closed lists come back NOT VALID so rows written since do not block going back
    for table, name in plan.CLOSED_LISTS:
        if table != 'projects':
            assert re.search(rf'ALTER TABLE {table} ADD CONSTRAINT {name} CHECK .* NOT VALID;', sql)


def test_the_entity_edge_result_key_is_the_primary_key_the_upsert_conflicts_on() -> None:
    from src.db.repos.results import RESULT_SPECS

    primary = tuple(Base.metadata.tables['entity_edges'].primary_key.columns.keys())
    assert RESULT_SPECS['entity_edges'].key == primary


def test_0019a_adds_the_machine_name_backfills_machine_entities_and_drops_it_down() -> None:
    name = 'src.db.migrations.versions.0019a_entity_machine_name'
    module = importlib.import_module(name)
    assert (module.revision, module.down_revision) == ('0019a_entity_machine_name', '0019_library')
    rendered = {}
    for step in ('upgrade', 'downgrade'):
        buffer = io.StringIO()
        context = MigrationContext.configure(
            dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
        )
        with Operations.context(context):
            getattr(module, step)()
        rendered[step] = ' '.join(buffer.getvalue().split())
    assert 'ALTER TABLE entities ADD COLUMN machine_name text;' in rendered['upgrade']
    assert (
        'UPDATE entities e SET machine_name = s.name FROM entity_state s '
        'WHERE s.entity_key = e.entity_key AND e.analyser_id IS NOT NULL;'
    ) in rendered['upgrade']
    assert rendered['upgrade'].index('ADD COLUMN') < rendered['upgrade'].index('UPDATE entities')
    assert rendered['downgrade'] == 'ALTER TABLE entities DROP COLUMN machine_name;'
    column = Base.metadata.tables['entities'].columns['machine_name']
    assert column.nullable
    assert column.server_default is None


def test_0019b_lets_the_erasure_job_delete_a_ready_partitions_rows_and_indexes_source_files() -> (
    None
):
    """The trigger function gains the erasure guard for a DELETE only (an UPDATE of a ready
    partition's row stays refused); the source-file index is built concurrently and the downgrade
    drops it and restores the project-delete-only function."""
    name = 'src.db.migrations.versions.0019b_erasure_allows'
    module = importlib.import_module(name)
    assert (module.revision, module.down_revision) == (
        '0019b_erasure_allows',
        '0019a_entity_machine_name',
    )
    rendered = {}
    for step in ('upgrade', 'downgrade'):
        buffer = io.StringIO()
        context = MigrationContext.configure(
            dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
        )
        with Operations.context(context):
            getattr(module, step)()
        rendered[step] = ' '.join(buffer.getvalue().split())
    guard = (
        "OR (TG_OP = 'DELETE' AND (op_project_delete_allows(OLD.project_id) "
        'OR op_erasure_allows(OLD.project_id))) THEN'
    )
    assert 'CREATE OR REPLACE FUNCTION cluster_children_ready_immutable()' in rendered['upgrade']
    assert 'SECURITY DEFINER SET search_path = public, pg_temp' in rendered['upgrade']
    assert guard in rendered['upgrade']
    assert (
        'CREATE INDEX CONCURRENTLY ix_ingest_source_files_image ON ingest_source_files '
        '(source_id, image_id);'
    ) in rendered['upgrade']
    assert 'op_erasure_allows' not in rendered['downgrade']
    assert (
        "OR (TG_OP = 'DELETE' AND (op_project_delete_allows(OLD.project_id))) THEN"
        in (rendered['downgrade'])
    )
    assert (
        'DROP INDEX CONCURRENTLY IF EXISTS ix_ingest_source_files_image;' in rendered['downgrade']
    )
    index = Base.metadata.tables['ingest_source_files'].indexes
    assert {(i.name, tuple(c.name for c in i.columns)) for i in index} >= {
        ('ix_ingest_source_files_image', ('source_id', 'image_id'))
    }


def test_0019d_builds_the_album_position_index_concurrently_and_models_it() -> None:
    """The partial index an album page in the person's order reads; the downgrade drops it, and the
    model carries the same columns and predicate."""
    module = importlib.import_module('src.db.migrations.versions.0019d_album_position_index')
    assert (module.revision, module.down_revision) == (
        '0019d_album_position_index',
        '0019c_media_track_span',
    )
    rendered = {}
    for step in ('upgrade', 'downgrade'):
        buffer = io.StringIO()
        context = MigrationContext.configure(
            dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
        )
        with Operations.context(context):
            getattr(module, step)()
        rendered[step] = ' '.join(buffer.getvalue().split())
    assert (
        'CREATE INDEX CONCURRENTLY ix_membership_state_position ON membership_state '
        "(entity_key, position, subject_key) WHERE subject_kind = 'photo';"
    ) in rendered['upgrade']
    assert (
        'DROP INDEX CONCURRENTLY IF EXISTS ix_membership_state_position;' in rendered['downgrade']
    )
    modelled = next(
        i
        for i in Base.metadata.tables['membership_state'].indexes
        if i.name == 'ix_membership_state_position'
    )
    assert [c.name for c in modelled.columns] == ['entity_key', 'position', 'subject_key']
    assert str(modelled.dialect_options['postgresql']['where']) == "subject_kind = 'photo'"


def test_0019e_builds_the_operations_kind_index_concurrently_and_models_it() -> None:
    """The (project, kind) index the Activity count answers from; the downgrade drops it, and the
    model carries the same columns."""
    module = importlib.import_module('src.db.migrations.versions.0019e_operations_kind_index')
    assert (module.revision, module.down_revision) == (
        '0019e_operations_kind_index',
        '0019d_album_position_index',
    )
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    rendered = {}
    for step in ('upgrade', 'downgrade'):
        buffer = io.StringIO()
        context = MigrationContext.configure(
            dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
        )
        with Operations.context(context):
            getattr(module, step)()
        rendered[step] = ' '.join(buffer.getvalue().split())
    assert (
        'CREATE INDEX CONCURRENTLY ix_label_operations_project_kind ON label_operations '
        '(project_id, kind);'
    ) in rendered['upgrade']
    assert (
        'DROP INDEX CONCURRENTLY IF EXISTS ix_label_operations_project_kind;'
        in rendered['downgrade']
    )
    modelled = next(
        i
        for i in Base.metadata.tables['label_operations'].indexes
        if i.name == 'ix_label_operations_project_kind'
    )
    assert [c.name for c in modelled.columns] == ['project_id', 'kind']


def test_0019f_adds_the_trash_columns_indexes_and_the_tombstone_table_and_models_them() -> None:
    """Two trash columns with their partial indexes (built concurrently), the GPX file hash, and the
    project-scoped tombstone table with its policy; the downgrade removes them in reverse."""
    module = importlib.import_module('src.db.migrations.versions.0019f_media_trash')
    assert (module.revision, module.down_revision) == (
        '0019f_media_trash',
        '0019e_operations_kind_index',
    )
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    rendered = {}
    for step in ('upgrade', 'downgrade'):
        buffer = io.StringIO()
        context = MigrationContext.configure(
            dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
        )
        with Operations.context(context):
            getattr(module, step)()
        rendered[step] = ' '.join(buffer.getvalue().split())
    up = rendered['upgrade']
    assert 'ALTER TABLE library_videos ADD COLUMN trashed_at timestamptz NULL' in up
    assert 'ALTER TABLE media_tracks ADD COLUMN source_sha256 bytea NULL' in up
    assert 'CREATE TABLE erased_originals' in up
    assert 'PRIMARY KEY (project_id, content_sha256)' in up
    assert 'ALTER TABLE erased_originals FORCE ROW LEVEL SECURITY' in up
    for name, table, key in (
        ('ix_library_videos_trashed', 'library_videos', 'video_key'),
        ('ix_media_tracks_trashed', 'media_tracks', 'track_key'),
    ):
        assert (
            f'CREATE INDEX CONCURRENTLY {name} ON {table} '
            f'(project_id, trashed_at DESC, {key} DESC) WHERE trashed_at IS NOT NULL'
        ) in up
        assert f'DROP INDEX CONCURRENTLY IF EXISTS {name};' in rendered['downgrade']
        modelled = next((i for i in Base.metadata.tables[table].indexes if i.name == name), None)
        if table == 'library_videos':  # 0037b dropped the column and this index with it
            assert modelled is None
            continue
        assert modelled is not None
        assert str(modelled.dialect_options['postgresql']['where']) == 'trashed_at IS NOT NULL'
    assert 'DROP TABLE erased_originals' in rendered['downgrade']
