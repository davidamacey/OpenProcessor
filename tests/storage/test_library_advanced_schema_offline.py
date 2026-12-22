"""Revision 0020_library_advanced rendered to SQL with no database, against the hand-written plan.

The expectations are in ``tests/db/_library_advanced_plan.py`` (written from INTERFACE section 3), never
read from the models or the migration. What only a server can answer (that the SQL runs, that the
policies refuse, that the models equal the database) is in ``tests/db/test_migrations.py``,
``test_schema_matches_plan.py`` and ``test_library_advanced_schema.py``.
"""

from __future__ import annotations

import importlib
import io
import re
from functools import cache
from pathlib import Path
from typing import Any

import _accounts_plan as accounts
import _culling_plan as culling
import _graph_schema_plan as graph
import _library9_plan as chapter9
import _library_advanced_plan as head_plan  # tests/db is put on the path by tests/storage/conftest.py
import _memories8_plan as chapter8
import _memory_event_plan as event_plan
import _privacy_reads_plan as privacy_reads
import _video_plan as chapter14
import pytest
from _released_names import as_released
from _storage_render import create_table_columns, create_tables
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.base import Base
from src.db.models.analysis import ANALYSER_KINDS
from src.db.models.boxes import READERS
from src.db.models.config import CONFIG_KINDS, PROJECT_STATE_KEYS
from src.db.models.gallery import ENTITY_KINDS
from src.db.models.region_text import RUN_TRIGGERS


class _PlanAt0020:
    """The plan of the head with the names 0076 changed put back: this revision renders the names it created."""

    def __getattr__(self, name: str) -> Any:
        return as_released(getattr(head_plan, name))


plan = _PlanAt0020()
MODULE = 'src.db.migrations.versions.0020_library_advanced'
VERSIONS = Path('src/db/migrations/versions')


#: Columns a revision after this chapter appended to these tables (0073 stores the processing choice, 0092 the look-alike key of a plate, 0104 a project's features).
LATER_COLUMNS = {
    'project_settings': ('processing', 'video_processing', 'features'),
    'box_state': ('text_key',),
}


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


def test_the_revision_chains_on_the_head_it_was_written_against() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0020_library_advanced'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision in named
    assert module.down_revision == '0019l_video_tracks_reader'


def test_every_planned_table_is_created_once_in_dependency_order_with_its_columns() -> None:
    created = create_tables(upgrade_sql())
    assert list(created) == list(plan.CREATION_ORDER)
    assert set(plan.CREATION_ORDER) == plan.TABLES
    for table, columns in plan.COLUMNS.items():
        assert create_table_columns(created[table]) == list(columns), table
    assert not set(plan.DROPPED_TABLES) & set(created)


def test_the_models_have_the_planned_tables_and_columns() -> None:
    for table, columns in head_plan.COLUMNS.items():
        later = (
            *chapter8.ADDED_COLUMNS.get(table, ()),  # revision 0026 appends to some of these tables
            *event_plan.ADDED_COLUMNS.get(table, ()),  # and 0029 to one
            *chapter9.ADDED_COLUMNS.get(table, ()),  # and 0031 to several
            *chapter14.ADDED_COLUMNS.get(table, ()),  # and 0037 to several
            *graph.ADDED_COLUMNS.get(table, ()),  # and 0051 to the events
            *privacy_reads.ADDED_COLUMNS.get(table, ()),  # and 0082 to the privacy row
            *culling.ADDED_COLUMNS.get(table, ()),  # and 0085 to the faces
            *{'music_tracks': ('analysis_attempted_at',)}.get(table, ()),  # and 0109 to the tracks
        )
        old, new = accounts.SEAM_COLUMNS.get(
            table, ('', '')
        )  # revision 0036 renames one column in place
        planned = [new if c == old else c for c in columns]
        renamed_table, was, now = privacy_reads.RENAMED_COLUMN  # revision 0082 renames one in place
        planned = [now if (table, c) == (renamed_table, was) else c for c in planned]
        planned = [c for c in planned if c not in culling.DROPPED_COLUMNS.get(table, ())]  # 0085
        assert [c.name for c in Base.metadata.tables[table].columns] == [*planned, *later], table
    for table, added in head_plan.ADDED_COLUMNS.items():
        names = [
            c.name
            for c in Base.metadata.tables[table].columns
            if c.name
            not in (
                *chapter9.ADDED_COLUMNS.get(table, ()),
                *chapter14.ADDED_COLUMNS.get(table, ()),
                *graph.ADDED_COLUMNS.get(table, ()),
                *culling.ADDED_COLUMNS.get(table, ()),
                *LATER_COLUMNS.get(table, ()),
            )
        ]
        assert names[-len(added) :] == list(added), table
    for table, dropped in head_plan.DROPPED_COLUMNS.items():
        assert not set(dropped) & {c.name for c in Base.metadata.tables[table].columns}, table
    assert not set(head_plan.DROPPED_TABLES) & set(Base.metadata.tables)


def test_the_existing_tables_gain_exactly_the_planned_columns_and_lose_the_dropped_ones() -> None:
    sql = upgrade_sql()
    added: dict[str, list[str]] = {}
    for table, body in re.findall(r'^ALTER TABLE (\w+) (ADD COLUMN [^;]*);', sql, flags=re.M):
        added.setdefault(table, []).extend(re.findall(r'ADD COLUMN (\w+) ', body))
    assert {t: tuple(c) for t, c in added.items()} == plan.ADDED_COLUMNS
    for dropped in plan.DROPPED_COLUMNS.values():
        for column in dropped:
            assert f'DROP COLUMN {column}' in sql
            assert f'ADD COLUMN {column} ' in downgrade_sql()
    assert 'blink' not in sql
    assert 'smile' not in sql
    assert 'group_kind' not in sql


@pytest.mark.parametrize('table', sorted(plan.TABLES - plan.UNPROTECTED))
def test_each_new_table_is_closed_by_forced_row_level_security(table: str) -> None:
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


def test_no_policy_is_made_for_any_other_table() -> None:
    assert sorted(re.findall(r'CREATE POLICY p_(\w+)_project', upgrade_sql())) == sorted(
        plan.TABLES
    )


def _check_list(sql: str, table: str, name: str) -> tuple[str, ...]:
    found = re.findall(
        rf'ALTER TABLE {table} ADD CONSTRAINT {name} CHECK \(\w+ IN \(([^)]*)\)\)', sql
    )
    assert len(found) == 1, (table, name)
    return tuple(re.findall(r"'([^']*)'", found[0]))


MODEL_LISTS = {
    ('box_texts', 'ck_box_texts_reader'): READERS,
    ('config_documents', 'ck_config_documents_kind'): CONFIG_KINDS,
    ('analysers', 'ck_analysers_kind'): ANALYSER_KINDS[
        :-4
    ],  # 0082 appends the two kinds of the video follow-up passes, 0085 the two of the culling stages
    ('entities', 'ck_entities_kind'): ENTITY_KINDS,
    ('region_text_runs', 'ck_region_text_runs_trigger'): RUN_TRIGGERS,
    ('project_state', 'ck_project_state_key'): PROJECT_STATE_KEYS,
}


# values later revisions added to a closed list of 0020 (the revision's own render keeps the old list):
# 0026 the ranking document, 0031 the automation document, 0090 the export template and the analysers of drawn and imported faces,
# 0037 the analysers of a video's analysis, face tracks, captions and highlight, 0077 the nightly re-open cursor
LATER_VALUES = {
    ('project_state', 'ck_project_state_key'): ('video_reopen_cursor',),
    ('config_documents', 'ck_config_documents_kind'): (
        'memories_ranking',
        'library_automation',
        'export_template',
    ),
    ('analysers', 'ck_analysers_kind'): (
        'face_drawn',
        'face_region_import',
        'video_analysis',
        'video_tracks',
        'video_captions',
        'video_highlight',
        'video_objects',
        'video_transcript',
        'graph',  # 0051: the graph build's analyser
        'plate_boxes',  # 0058: the library's plate reading
        'plate_read',
    ),
}

# values a later revision's kind list put into the render of this one: 0020 reads the model's list of entity
# kinds, so 0051's three kinds are in its render (a fresh database ends at the same list through 0051)
LATER_RENDERED = {
    ('entities', 'ck_entities_kind'): ('frequent_place', 'social_group', 'holiday'),
    # 0058: the same for the plate line reader and the library pass (0020 reads the models' lists of both)
    ('box_texts', 'ck_box_texts_reader'): ('line_reader',),
    ('region_text_runs', 'ck_region_text_runs_trigger'): ('library_pass',),
}


@pytest.mark.parametrize(('table', 'name'), sorted(plan.CLOSED_LISTS))
def test_each_widened_closed_list_is_the_plans_and_the_models(table: str, name: str) -> None:
    expected = plan.CLOSED_LISTS[table, name]
    assert _check_list(upgrade_sql(), table, name) == expected + LATER_RENDERED.get(
        (table, name), ()
    )
    assert MODEL_LISTS[table, name] == (
        *expected,
        *LATER_VALUES.get((table, name), ()),
        *LATER_RENDERED.get((table, name), ()),
    )


@pytest.mark.parametrize(('table', 'name'), sorted(plan.TABLE_CHECKS))
def test_each_check_inside_a_table_is_the_plans(table: str, name: str) -> None:
    expected = plan.TABLE_CHECKS[table, name]
    statement = create_tables(upgrade_sql())[table]
    found = re.search(rf'CONSTRAINT {name} CHECK \(([^\n]*?)\),?\n', statement)
    assert found, (table, name)
    assert tuple(re.findall(r"'([^']*)'", found.group(1))) == expected
    assert name in plan.NAMED_CHECKS
    # a column that may be empty says so: its check lets a null through
    assert ('IS NULL OR' in found.group(1)) == (name.endswith('_mood'))


def test_a_mood_other_than_the_three_is_refused_and_a_missing_one_is_allowed() -> None:
    sql = upgrade_sql()
    for table in ('memory_details', 'music_tracks'):
        check = re.search(
            rf'CONSTRAINT ck_{table}_mood CHECK \(([^\n]*?)\),?\n', create_tables(sql)[table]
        )
        assert check
        assert check.group(1) == "mood IS NULL OR mood IN ('calm', 'warm', 'upbeat')"


def test_the_tier_checks_of_the_two_text_tables_allow_a_missing_tier() -> None:
    sql = upgrade_sql()
    assert (
        'ALTER TABLE box_texts ADD CONSTRAINT ck_box_texts_tier '
        "CHECK (tier IS NULL OR tier IN ('confident', 'partial', 'none'));"
    ) in sql
    assert (
        'ALTER TABLE box_state ADD CONSTRAINT ck_box_state_text_tier '
        "CHECK (text_tier IS NULL OR text_tier IN ('confident', 'partial', 'none'));"
    ) in sql


def test_every_rule_foreign_key_and_photo_foreign_key_cascades() -> None:
    created = create_tables(upgrade_sql())
    for table in ('exclusion_audit', 'photo_exclusions', 'exclusion_candidates'):
        assert re.search(
            r'FOREIGN KEY \(rule_key\) REFERENCES exclusion_rules\(rule_key\) ON DELETE CASCADE',
            created[table],
        ), table
    for table, column in (
        ('photo_exclusions', 'photo_key'),
        ('exclusion_candidates', 'photo_key'),
        ('memory_member_details', 'photo_key'),
        ('featured_log', 'photo_key'),
        ('render_members', 'photo_key'),
    ):
        assert (
            f'FOREIGN KEY ({column}) REFERENCES photos(photo_key) ON DELETE CASCADE'
            in created[table]
        )


def test_the_calendar_upsert_keys_exist_and_no_second_source_index_is_made() -> None:
    created = create_tables(upgrade_sql())
    assert (
        'CONSTRAINT uq_calendar_sources_account_external UNIQUE (account_key, external_id)'
        in created['calendar_sources']
    )
    assert (
        'CONSTRAINT uq_calendar_events_source_external UNIQUE (source_key, external_id)'
        in created['calendar_events']
    )
    assert 'ix_calendar_events_source ' not in upgrade_sql()


def test_one_google_account_per_openid_subject_and_the_recurrence_lines_are_stored() -> None:
    sql = upgrade_sql()
    assert (
        'CREATE UNIQUE INDEX uq_calendar_accounts_google_identity ON calendar_accounts '
        "(provider_subject, project_id) WHERE provider = 'google'"
    ) in sql
    assert 'provider_subject text NULL' in create_tables(sql)['calendar_accounts']
    assert 'recurrence text[] NULL' in create_tables(sql)['calendar_events']
    assert (
        'CREATE INDEX ix_calendar_events_recurring ON calendar_events '
        '(project_id, calendar_event_key) WHERE recurrence IS NOT NULL'
    ) in sql
    assert (
        'CREATE INDEX ix_calendar_events_instances ON calendar_events '
        '(source_key, recurring_event_id) WHERE recurring_event_id IS NOT NULL'
    ) in sql


def test_music_tracks_are_identified_by_music_track_key_not_track_key() -> None:
    columns = plan.COLUMNS['music_tracks']
    assert columns[0] == 'music_track_key'
    assert 'track_key' not in columns
    assert plan.IDENTITY_KEYS['music_tracks'] == 'music_track_key'
    assert (
        'music_track_key bigint GENERATED ALWAYS AS IDENTITY'
        in create_tables(upgrade_sql())['music_tracks']
    )


def test_only_sharpness_is_added_to_faces() -> None:
    assert plan.ADDED_COLUMNS['faces'] == ('sharpness',)
    assert 'ALTER TABLE faces ADD COLUMN sharpness real NULL;' in upgrade_sql()


def test_the_group_of_a_stack_names_its_automatic_top() -> None:
    sql = upgrade_sql()
    assert (
        'ALTER TABLE near_dup_groups ADD COLUMN auto_top_key bigint NULL '
        'CONSTRAINT fk_near_dup_groups_auto_top_key_photos '
        'REFERENCES photos(photo_key) ON DELETE SET NULL;'
    ) in sql
    assert (
        'CREATE INDEX ix_near_dup_groups_auto_top_key ON near_dup_groups (auto_top_key) WHERE'
        in sql
    )


def test_every_planned_index_is_created_and_modelled() -> None:
    sql = upgrade_sql()
    created = set(
        re.findall(r'^CREATE (?:UNIQUE )?INDEX (?:CONCURRENTLY )?(\w+) ', sql, flags=re.M)
    )
    planned = plan.PARTIAL_INDEXES | plan.PLAIN_INDEXES
    assert created == planned
    modelled = {i.name for t in Base.metadata.tables.values() for i in t.indexes}
    assert planned <= modelled


def test_the_indexes_of_filled_tables_are_built_concurrently_before_the_transaction_work() -> None:
    sql = upgrade_sql()
    concurrent = re.findall(r'^CREATE INDEX CONCURRENTLY (\w+) ', sql, flags=re.M)
    assert tuple(concurrent) == plan.CONCURRENT_INDEXES
    first_ddl = sql.index('ALTER TABLE box_texts ADD COLUMN')
    assert 'CREATE INDEX CONCURRENTLY ix_box_texts_vote' not in sql
    assert sql.index('CREATE INDEX ix_box_texts_vote ') > first_ddl
    for name in concurrent:
        assert sql.index(f'CREATE INDEX CONCURRENTLY {name} ') < first_ddl
        assert f'DROP INDEX CONCURRENTLY IF EXISTS {name};' in sql
        assert f'DROP INDEX CONCURRENTLY IF EXISTS {name};' in downgrade_sql()


def test_the_candidate_key_treats_a_missing_face_as_one_value() -> None:
    assert (
        'CREATE UNIQUE INDEX uq_exclusion_candidates_rule_photo_evidence_face ON exclusion_candidates '
        '(rule_key, photo_key, evidence, face_key) NULLS NOT DISTINCT;'
    ) in upgrade_sql()


def test_the_two_vote_tables_are_dropped_and_the_trigger_and_key_are_renamed_with_their_rows() -> (
    None
):
    sql = upgrade_sql()
    members = sql.index('DROP TABLE region_text_consensus_members;')
    assert members < sql.index('DROP TABLE region_text_consensus_groups;')
    for old, new, table, column, constraint in (
        ('consensus', 'vote', 'region_text_runs', 'trigger', 'ck_region_text_runs_trigger'),
        (
            'region_text_consensus_marker',
            'region_text_vote_marker',
            'project_state',
            'key',
            'ck_project_state_key',
        ),
    ):
        drop = sql.index(f'ALTER TABLE {table} DROP CONSTRAINT {constraint};')
        update = sql.index(f"UPDATE {table} SET {column} = '{new}' WHERE {column} = '{old}';")
        add = sql.index(f'ALTER TABLE {table} ADD CONSTRAINT {constraint} CHECK')
        assert drop < update < add


def test_the_downgrade_renames_the_rows_back_before_the_old_check_and_makes_the_vote_tables() -> (
    None
):
    sql = downgrade_sql()
    for old, new, table, column, constraint in (
        ('consensus', 'vote', 'region_text_runs', 'trigger', 'ck_region_text_runs_trigger'),
        (
            'region_text_consensus_marker',
            'region_text_vote_marker',
            'project_state',
            'key',
            'ck_project_state_key',
        ),
    ):
        drop = sql.index(f'ALTER TABLE {table} DROP CONSTRAINT {constraint};')
        update = sql.index(f"UPDATE {table} SET {column} = '{old}' WHERE {column} = '{new}';")
        add = sql.index(f'ALTER TABLE {table} ADD CONSTRAINT {constraint} CHECK')
        assert drop < update < add
    created = create_tables(sql)
    assert set(created) == set(plan.DROPPED_TABLES)
    for table in plan.DROPPED_TABLES:
        assert f'ALTER TABLE {table} FORCE ROW LEVEL SECURITY' in sql
    assert 'DROP INDEX' not in sql.split('DROP TABLE')[-1]


def test_the_downgrade_drops_every_table_the_upgrade_made_in_reverse_order() -> None:
    dropped = re.findall(r'^DROP TABLE (\w+);', downgrade_sql(), flags=re.M)
    assert dropped == list(reversed(plan.CREATION_ORDER))


def test_the_downgrade_removes_the_claim_kind_rows_it_seeded() -> None:
    sql = downgrade_sql()
    row = re.search(r'DELETE FROM claim_kinds WHERE kind IN \(([^)]*)\);', sql)
    assert row
    assert tuple(re.findall(r"'([^']*)'", row.group(1))) == plan.CLAIM_KINDS
    assert 'INSERT INTO claim_kinds' in upgrade_sql()


def test_the_downgrade_narrows_closed_lists_that_other_rows_may_use_as_not_valid() -> None:
    sql = downgrade_sql()
    for table, name in (('analysers', 'ck_analysers_kind'), ('entities', 'ck_entities_kind')):
        assert re.search(rf'ALTER TABLE {table} ADD CONSTRAINT {name} CHECK .* NOT VALID;', sql)
    assert "DELETE FROM box_texts WHERE reader = 'vote';" in sql


def test_old_revisions_keep_the_sql_they_always_rendered() -> None:
    """The frozen copies of the lists 0020 changes: 0007 still checks ``consensus`` and makes its
    group tables, 0019 still sets 18 analyser kinds."""
    old = _render('src.db.migrations.versions.0007_region_text', 'upgrade')
    assert "trigger IN ('region_pass', 'reread', 'consensus')" in old
    assert 'region_text_consensus_groups' in old
    assert 'region_text_consensus_marker' in old
    assert "'vote'" not in old
    nineteen = _render('src.db.migrations.versions.0019_library', 'upgrade')
    analysers = re.search(
        r'ADD CONSTRAINT ck_analysers_kind CHECK \(kind IN \(([^)]*)\)\)', nineteen
    )
    assert analysers
    kinds = re.findall(r"'([^']*)'", analysers.group(1))
    assert len(kinds) == 18
    assert not {'events', 'signals'} & set(kinds)


def test_every_new_table_states_its_writer_and_reader() -> None:
    from src.db.table_use import TABLE_USE

    assert head_plan.TABLES - set(TABLE_USE) == set()
    assert all(len(TABLE_USE[t]) == 3 and all(TABLE_USE[t]) for t in head_plan.TABLES)


def test_every_catalogue_kind_is_seeded_by_the_revision_and_the_new_ones_are_in_the_catalogue() -> (
    None
):
    from src.domain.claim_kinds import KINDS

    sql = upgrade_sql()
    insert = sql[sql.index('INSERT INTO claim_kinds') :].split(';')[0]
    assert 'ON CONFLICT (kind) DO NOTHING' in insert
    for kind in KINDS:
        assert f"'{kind.value}'" in insert
    assert set(plan.CLAIM_KINDS) <= {k.value for k in KINDS}


def test_no_index_built_before_the_columns_names_a_column_the_revision_adds() -> None:
    """A concurrent index is built first, before any column exists that this revision adds."""
    for statement in re.findall(r'^CREATE INDEX CONCURRENTLY .*$', upgrade_sql(), flags=re.M):
        table = re.search(r' ON (\w+) ', statement)
        assert table
        added = plan.ADDED_COLUMNS.get(table.group(1), ())
        assert not [c for c in added if re.search(rf'\b{c}\b', statement)], statement
