"""Revision 0031_library_completeness rendered to SQL with no database, against the hand-written plan.

The expectations are in ``tests/db/_library9_plan.py`` (written from INTERFACE section 3 of chapter 9), never
read from the models or the migration. What only a server can answer (that the SQL runs, that the policies
refuse, that the collation orders as claimed, that the models equal the database) is in
``tests/db/test_library9_schema.py``, ``test_migrations.py`` and the whole-schema comparisons.
"""

from __future__ import annotations

import importlib
import io
import re
from functools import cache
from pathlib import Path
from typing import Any

import _colour_plan as colour
import _library9_plan as plan  # tests/db is put on the path by tests/storage/conftest.py
import pytest
from _schema_head import HEAD
from _storage_render import create_table_columns, create_tables
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory

from scripts.db import migrate
from src.config.queue import TaskQueues
from src.db.base import Base
from src.db.migrations.schema_0031 import changes, tables
from src.db.schema_check import code_head
from src.services.erasure import catalogue


MODULE = 'src.db.migrations.versions.0031_library_completeness'
PROBE_QUEUE_MODULE = 'src.db.migrations.versions.0033_probe_queue'
VERSIONS = Path('src/db/migrations/versions')
BASE_HEAD = '0030_collection_words'
VIDEO_ANALYSER_KINDS = (
    'video_analysis', 'video_tracks', 'video_captions', 'video_highlight', 'video_objects',
    'video_transcript',
)  # fmt: skip


def _render(module_name: str, name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(module_name), name)()
    return buffer.getvalue()


@cache
def upgrade_sql() -> str:
    return _render(MODULE, 'upgrade')


@cache
def downgrade_sql() -> str:
    return _render(MODULE, 'downgrade')


def test_the_revision_chains_on_the_head_it_was_written_against_and_is_the_one_head() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0031_library_completeness'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision in named
    assert module.down_revision == BASE_HEAD
    assert code_head() == HEAD
    assert ScriptDirectory.from_config(migrate.alembic_config()).get_heads() == [code_head()]


def test_every_planned_table_is_created_once_in_dependency_order_with_its_columns() -> None:
    created = create_tables(upgrade_sql())
    assert list(created) == list(plan.CREATION_ORDER)
    assert set(plan.CREATION_ORDER) == plan.TABLES
    for table, columns in plan.COLUMNS.items():
        assert create_table_columns(created[table]) == list(columns), table


def test_the_models_have_the_planned_tables_and_columns() -> None:
    for table, columns in plan.COLUMNS.items():
        assert [c.name for c in Base.metadata.tables[table].columns] == list(columns), table
    for table, added in plan.ADDED_COLUMNS.items():
        names = [c.name for c in Base.metadata.tables[table].columns]
        # 0047 moves a photo's colours out of the signals row: its column is no longer modelled
        gone = colour.DROPPED_COLUMNS.get(table, ())
        assert {c for c in added if c not in gone} <= set(names), table


def test_the_existing_tables_gain_exactly_the_planned_columns_with_constant_defaults() -> None:
    sql = upgrade_sql()
    added: dict[str, list[str]] = {}
    for table, body in re.findall(r'^ALTER TABLE (\w+) (ADD COLUMN [^;]*);', sql, flags=re.M):
        added.setdefault(table, []).extend(re.findall(r'ADD COLUMN (\w+) ', body))
        added[table].extend(re.findall(r', ADD COLUMN (\w+) ', body))
    assert {t: tuple(dict.fromkeys(c)) for t, c in added.items()} == plan.ADDED_COLUMNS
    defaults = [
        d
        for body in re.findall(r'ADD COLUMN [^;]*;', sql)
        for d in re.findall(r'DEFAULT ([^,;]*)', body)
    ]
    assert defaults == ["'1'", "'1'", "'near_copy'"]
    assert 'DROP COLUMN' not in sql


def test_the_transaction_ids_take_their_volatile_default_after_a_constant_one() -> None:
    """Audit B2: ``added_xid`` is added with the constant ``'1'`` (no rewrite of ``photos`` or ``claims``), and
    ``pg_current_xact_id()`` becomes the default afterwards, for the rows inserted from then on."""
    sql = upgrade_sql()
    for table in ('photos', 'claims'):
        added = f"ALTER TABLE {table} ADD COLUMN added_xid xid8 NOT NULL DEFAULT '1';"
        volatile = f'ALTER TABLE {table} ALTER COLUMN added_xid SET DEFAULT pg_current_xact_id();'
        assert sql.index(added) < sql.index(volatile), table
    assert 'ALTER TABLE claims DROP COLUMN added_xid;' in downgrade_sql()


@pytest.mark.parametrize('table', sorted(plan.TABLES - plan.UNPROTECTED))
def test_each_new_project_table_is_closed_by_forced_row_level_security(table: str) -> None:
    sql = upgrade_sql()
    assert 'project_id' in plan.COLUMNS[table]
    assert f'ALTER TABLE {table} ENABLE ROW LEVEL SECURITY' in sql
    assert f'ALTER TABLE {table} FORCE ROW LEVEL SECURITY' in sql
    expected = '(SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())'
    policy = re.search(
        rf'CREATE POLICY p_{table}_project ON {table} FOR ALL USING \((.*?)\) WITH CHECK \((.*?)\);',
        sql,
    )
    assert policy
    assert policy.group(1) == policy.group(2) == expected


def test_the_queue_table_and_the_points_have_no_project_and_no_policy() -> None:
    sql = upgrade_sql()
    for table in plan.UNPROTECTED:
        assert 'project_id' not in plan.COLUMNS[table]
        assert f'ALTER TABLE {table} ENABLE ROW LEVEL SECURITY' not in sql
    assert sorted(re.findall(r'CREATE POLICY p_(\w+)_project', sql)) == sorted(
        plan.TABLES - plan.UNPROTECTED
    )


LATER_RENDERED = {'config_documents': ('export_template',)}


def _check_list(sql: str, table: str, name: str) -> tuple[str, ...]:
    found = re.findall(
        rf'ALTER TABLE {table} ADD CONSTRAINT {name} CHECK \(\w+ IN \(([^)]*)\)\)', sql
    )
    assert len(found) == 1, (table, name)
    return tuple(re.findall(r"'([^']*)'", found[0]))


@pytest.mark.parametrize(('table', 'name'), sorted(plan.CLOSED_LISTS))
def test_each_widened_closed_list_is_the_plans_and_the_models(table: str, name: str) -> None:
    from src.db.models.analysis import ANALYSER_KINDS
    from src.db.models.config import CONFIG_KINDS
    from src.db.models.jobs import PAUSE_REASONS

    models = {
        # 0037 appends the video kinds, 0051 the graph's, 0058 the two of the library's plate reading
        'analysers': ANALYSER_KINDS[: -len(VIDEO_ANALYSER_KINDS) - 3 - 2 - 2],
        'config_documents': CONFIG_KINDS,
        'jobs': PAUSE_REASONS,
    }
    expected = plan.CLOSED_LISTS[table, name]
    # this revision reads the model's list of config kinds (and a released revision is not edited), so the kind 0090
    # adds is in its render; 0090 makes the same check again, which is why it is safe to run after it
    rendered = (*expected, *LATER_RENDERED.get(table, ()))
    assert _check_list(upgrade_sql(), table, name) == rendered
    assert models[table] == rendered


@pytest.mark.parametrize(('table', 'name'), sorted(plan.COLUMN_CHECKS))
def test_each_check_beside_a_new_column_is_the_plans(table: str, name: str) -> None:
    expected = plan.COLUMN_CHECKS[table, name]
    found = re.findall(
        rf'ALTER TABLE {table} ADD CONSTRAINT {name} CHECK \((?:\w+ IS NULL OR )?\w+ IN \(([^)]*)\)\)',
        upgrade_sql(),
    )
    assert len(found) == 1
    # 0031 renders the model's list of stack reasons, which 0085 widened with ``raw_pair`` (0085 swaps the check)
    later = (
        ('raw_pair',) if (table, name) == ('near_dup_groups', 'ck_near_dup_groups_reason') else ()
    )
    assert tuple(re.findall(r"'([^']*)'", found[0])) == (*expected, *later)
    assert name in plan.NAMED_CHECKS


@pytest.mark.parametrize(('table', 'name'), sorted(plan.TABLE_CHECKS))
def test_each_check_inside_a_new_table_is_the_plans(table: str, name: str) -> None:
    expected = plan.TABLE_CHECKS[table, name]
    found = re.search(
        rf'CONSTRAINT {name} CHECK \(([^\n]*?)\),?\n', create_tables(upgrade_sql())[table]
    )
    assert found
    assert tuple(re.findall(r"'([^']*)'", found.group(1))) == expected
    assert name in plan.NAMED_CHECKS


def _probe_queue() -> Any:
    return importlib.import_module(PROBE_QUEUE_MODULE)


def test_the_queue_list_is_frozen_and_is_the_queues_the_build_declared_then() -> None:
    """0031 froze its list; a queue added later widens the check in its own revision (0033_probe_queue
    holds ``gpu_probe``, 0034 ``backup``, 0037 ``media_analyse``), so each frozen list is a prefix of what the
    build declares now."""
    assert plan.TABLE_CHECKS['queue_controls', 'ck_queue_controls_queue'] == tables.QUEUE_NAMES_0031
    probe = _probe_queue().QUEUE_NAMES_0033
    assert probe == (*tables.QUEUE_NAMES_0031, 'gpu_probe')
    assert TaskQueues.ALL[: len(probe)] == probe


def test_the_probe_queue_revision_chains_on_0032_and_is_in_the_one_chain() -> None:
    module = _probe_queue()
    assert module.revision == '0033_probe_queue'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0032_understanding_indexes'
    script = ScriptDirectory.from_config(migrate.alembic_config())
    assert module.revision in {r.revision for r in script.walk_revisions()}
    assert script.get_heads() == [code_head()]


def test_the_probe_queue_revision_swaps_the_queue_check_for_the_widened_list() -> None:
    up = _render(PROBE_QUEUE_MODULE, 'upgrade')
    assert re.findall(r'ALTER TABLE (\w+) (DROP CONSTRAINT \w+|ADD CONSTRAINT \w+)', up) == [
        ('queue_controls', 'DROP CONSTRAINT ck_queue_controls_queue'),
        ('queue_controls', 'ADD CONSTRAINT ck_queue_controls_queue'),
    ]
    assert (
        _check_list(up, 'queue_controls', 'ck_queue_controls_queue')
        == _probe_queue().QUEUE_NAMES_0033
    )
    assert 'NOT VALID' not in up


def test_the_probe_queue_revision_removes_a_probe_hold_and_restores_the_0031_list_on_the_way_down() -> (
    None
):
    down = _render(PROBE_QUEUE_MODULE, 'downgrade')
    assert down.index("DELETE FROM queue_controls WHERE queue = 'gpu_probe'") < down.index(
        'ADD CONSTRAINT ck_queue_controls_queue'
    )
    assert _check_list(down, 'queue_controls', 'ck_queue_controls_queue') == tables.QUEUE_NAMES_0031


def test_an_import_item_names_exactly_one_subject() -> None:
    created = create_tables(upgrade_sql())['library_import_items']
    assert 'CHECK ((photo_key IS NULL) <> (entity_key IS NULL))' in created
    assert 'PRIMARY KEY (project_id, source_kind, subject_kind, source_ref)' in created
    assert 'fields jsonb NOT NULL' in created
    assert 'op_id uuid NULL' in created


def test_the_faces_may_lack_a_detection_together_and_the_old_checks_come_back_on_the_way_down() -> (
    None
):
    up = upgrade_sql()
    assert (
        'ALTER TABLE faces ALTER COLUMN landmarks DROP NOT NULL, ALTER COLUMN det_score DROP NOT NULL;'
    ) in up
    assert 'ALTER TABLE faces DROP CONSTRAINT ck_faces_landmarks;' in up
    assert (
        'ALTER TABLE faces ADD CONSTRAINT ck_faces_landmarks '
        'CHECK (landmarks IS NULL OR cardinality(landmarks) = 10);'
    ) in up
    assert (
        'ALTER TABLE faces ADD CONSTRAINT ck_faces_detection_pair '
        'CHECK ((landmarks IS NULL) = (det_score IS NULL));'
    ) in up
    down = downgrade_sql()
    assert changes.FACES_WITHOUT_DETECTION_SENTENCE in down
    assert down.index(changes.FACES_WITHOUT_DETECTION_SENTENCE) < down.index(
        'ALTER TABLE faces ALTER COLUMN landmarks SET NOT NULL'
    )
    assert 'ALTER TABLE faces DROP CONSTRAINT ck_faces_detection_pair;' in down
    assert (
        'ALTER TABLE faces ADD CONSTRAINT ck_faces_landmarks CHECK (cardinality(landmarks) = 10);'
    ) in down


def test_the_primary_keys_and_the_unique_keys_are_the_interfaces() -> None:
    created = create_tables(upgrade_sql())
    assert 'PRIMARY KEY (finding_key)' in created['library_health_findings']
    assert 'PRIMARY KEY (rule_id, action_id, photo_key)' in created['automation_runs']
    assert 'PRIMARY KEY (rule_id)' in created['automation_cursors']
    assert 'PRIMARY KEY (photo_key)' in created['storage_tree_links']
    assert 'PRIMARY KEY (project_id)' in created['library_statistics']
    assert 'PRIMARY KEY (queue)' in created['queue_controls']
    assert (
        'CONSTRAINT uq_storage_tree_links_link_path UNIQUE (project_id, link_path)'
        in created['storage_tree_links']
    )
    assert "after_xid xid8 NOT NULL DEFAULT '0'" in created['automation_cursors']
    assert 'after_key bigint NOT NULL DEFAULT 0' in created['automation_cursors']


def test_the_indexes_are_exactly_the_planned_ones_and_partial_where_planned() -> None:
    sql = upgrade_sql()
    statements = re.findall(r'^CREATE (?:UNIQUE )?INDEX (\w+) ON [^;]*;', sql, flags=re.M)
    assert sorted(statements) == sorted(plan.PARTIAL_INDEXES | plan.PLAIN_INDEXES)
    for match in re.finditer(r'^CREATE (?:UNIQUE )?INDEX (\w+) ON ([^;]*);', sql, flags=re.M):
        assert (' WHERE ' in match.group(2)) == (match.group(1) in plan.PARTIAL_INDEXES), (
            match.group(1)
        )
    assert 'CONCURRENTLY' not in sql


def test_the_folder_index_is_a_collated_column_not_an_expression() -> None:
    assert (
        'CREATE INDEX ix_photos_storage_key_c ON photos '
        '(project_id, storage_key COLLATE "C", photo_key);'
    ) in upgrade_sql()
    assert 'ix_photos_storage_key ON' not in upgrade_sql()  # the equality index stays untouched


def test_the_key_statements_are_written_as_the_interface_gives_them() -> None:
    sql = upgrade_sql()
    for statement in (
        (
            'CREATE INDEX ix_person_details_pinned ON person_details (project_id, pinned_at) '
            'WHERE pinned_at IS NOT NULL;'
        ),
        (
            'CREATE INDEX ix_erased_originals_quarantine ON erased_originals '
            '(project_id, quarantined_at DESC) WHERE quarantine_key IS NOT NULL;'
        ),
        (
            'CREATE INDEX ix_face_state_review ON face_state '
            "(project_id, person_entity_key, face_key) WHERE person_state = 'suggested';"
        ),
        'CREATE INDEX ix_photo_signals_colours ON photo_signals USING gin (project_id, colours);',
        (
            'CREATE INDEX ix_photo_signals_no_colours ON photo_signals (project_id, photo_key) '
            'WHERE colours IS NULL;'
        ),
        'CREATE INDEX ix_photos_checked ON photos (project_id, checked_at NULLS FIRST, photo_key);',
        (
            'CREATE INDEX ix_photos_uploaded ON photos (project_id, photo_key) '
            "WHERE starts_with(storage_key, 'store/');"
        ),
        (
            'CREATE UNIQUE INDEX uq_library_health_findings_target ON library_health_findings '
            "(project_id, kind, coalesce(photo_key, 0), coalesce(path, ''));"
        ),
        (
            'CREATE INDEX ix_library_health_open ON library_health_findings (project_id, finding_key DESC) '
            'WHERE dismissed_at IS NULL AND resolved_at IS NULL;'
        ),
        (
            'CREATE INDEX ix_library_health_closed ON library_health_findings (project_id, finding_key DESC) '
            'WHERE dismissed_at IS NOT NULL OR resolved_at IS NOT NULL;'
        ),
        (
            'CREATE INDEX ix_library_videos_size ON library_videos (project_id, size_bytes DESC) '
            'WHERE trashed_at IS NULL;'
        ),
        (
            'CREATE INDEX ix_claims_face_confirmed ON claims (project_id, added_xid, claim_id) '
            "WHERE kind = 'face_confirmed';"
        ),
        (
            'CREATE INDEX ix_claims_mark_photo ON claims (photo_key, claim_id) '
            "WHERE kind IN ('favourite_set', 'archived_set');"
        ),
        'CREATE INDEX ix_photos_added_xid ON photos (project_id, added_xid, photo_key);',
        'CREATE INDEX ix_geo_points_point ON geo_points USING gist (point(lon, lat));',
        (
            'CREATE INDEX ix_photo_places_point ON photo_places (project_id, point_gers_id) '
            'WHERE point_gers_id IS NOT NULL;'
        ),
    ):
        assert statement in sql, statement


def test_the_foreign_keys_of_the_new_tables_cascade_or_set_null_as_planned() -> None:
    created = create_tables(upgrade_sql())
    for table, column, ref, action in (
        ('library_health_findings', 'photo_key', 'photos(photo_key)', 'CASCADE'),
        ('library_health_findings', 'job_id', 'jobs(id)', 'SET NULL'),
        ('library_import_items', 'photo_key', 'photos(photo_key)', 'CASCADE'),
        ('library_import_items', 'entity_key', 'entities(entity_key)', 'CASCADE'),
        ('automation_runs', 'photo_key', 'photos(photo_key)', 'CASCADE'),
        ('automation_runs', 'rule_id', 'config_documents(id)', 'CASCADE'),
        ('automation_cursors', 'rule_id', 'config_documents(id)', 'CASCADE'),
        ('storage_tree_links', 'photo_key', 'photos(photo_key)', 'CASCADE'),
    ):
        assert f'FOREIGN KEY ({column}) REFERENCES {ref} ON DELETE {action}' in created[table], (
            table,
            column,
        )


def test_the_upgrade_seeds_the_pin_claim_kind_and_the_downgrade_removes_it() -> None:
    sql = upgrade_sql()
    insert = sql[sql.index('INSERT INTO claim_kinds') :].split(';')[0]
    for kind in plan.CLAIM_KINDS:
        assert f"'{kind}', 'entity', 'entity', false, false" in insert
    row = re.search(r'DELETE FROM claim_kinds WHERE kind IN \(([^)]*)\);', downgrade_sql())
    assert row
    assert tuple(re.findall(r"'([^']*)'", row.group(1))) == plan.CLAIM_KINDS


def test_the_downgrade_undoes_every_change_and_restores_the_old_lists_not_valid() -> None:
    sql = downgrade_sql()
    assert re.findall(r'^DROP TABLE (\w+);', sql, flags=re.M) == list(reversed(plan.CREATION_ORDER))
    dropped: dict[str, list[str]] = {}
    for table, body in re.findall(r'^ALTER TABLE (\w+) (DROP COLUMN [^;]*);', sql, flags=re.M):
        dropped[table] = re.findall(r'DROP COLUMN (\w+)', body)
    assert {t: tuple(c) for t, c in dropped.items()} == dict(plan.ADDED_COLUMNS)
    for index in (
        'ix_photos_storage_key_c',
        'ix_library_videos_size',
        'ix_claims_face_confirmed',
        'ix_claims_mark_photo',
        'ix_face_state_review',
        'ix_photo_places_point',
    ):
        assert f'DROP INDEX {index};' in sql
    for (table, name), old in plan.PREVIOUS_LISTS.items():
        restored = re.search(
            rf'ALTER TABLE {table} ADD CONSTRAINT {name} CHECK \(\w+ IN \(([^)]*)\)\) NOT VALID;',
            sql,
        )
        assert restored, (table, name)
        assert tuple(re.findall(r"'([^']*)'", restored.group(1))) == old


def test_the_frozen_lists_keep_the_older_revisions_rendering_what_they_always_did() -> None:
    twenty = _render('src.db.migrations.versions.0020_library_advanced', 'upgrade')
    analysers = re.search(
        r'ALTER TABLE analysers ADD CONSTRAINT ck_analysers_kind CHECK \(kind IN \(([^)]*)\)\)',
        twenty,
    )
    assert analysers
    assert not {'face_drawn', 'face_region_import'} & set(
        re.findall(r"'([^']*)'", analysers.group(1))
    )
    assert "'signals'" in analysers.group(1)
    twenty_six = _render('src.db.migrations.versions.0026_memories_calendar', 'upgrade')
    config = re.search(
        r'ALTER TABLE config_documents ADD CONSTRAINT ck_config_documents_kind CHECK \(kind IN \(([^)]*)\)\)',
        twenty_six,
    )
    assert config
    assert 'library_automation' not in config.group(1)
    assert 'memories_ranking' in config.group(1)


def test_every_new_table_is_in_the_table_use_list_and_every_subject_key_in_the_erasure_catalogue() -> (
    None
):
    from src.db.table_use import TABLE_USE

    assert plan.TABLES - set(TABLE_USE) == set()
    assert all(len(TABLE_USE[t]) == 3 and all(TABLE_USE[t]) for t in plan.TABLES)
    reach = {(e.table, e.column, e.reach, e.via) for e in catalogue.CATALOGUE}
    for table in (
        'library_health_findings',
        'library_import_items',
        'automation_runs',
        'storage_tree_links',
    ):
        assert (table, 'photo_key', 'cascade', 'photos') in reach, table
    assert ('library_import_items', 'entity_key', 'cascade', 'entities') in reach
    # a cursor goes with its rule's document and statistics with the project: neither holds a subject key
    assert not {'automation_cursors', 'library_statistics'} & catalogue.tables()


def test_the_stats_and_the_cursor_tables_are_project_scoped_with_a_project_key() -> None:
    created = create_tables(upgrade_sql())
    for table in ('library_statistics', 'automation_cursors'):
        assert 'project_id uuid NOT NULL' in created[table]
