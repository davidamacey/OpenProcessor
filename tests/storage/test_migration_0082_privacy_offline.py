"""Revision 0082_privacy_and_video_reads rendered to SQL with no database (plan 15 sections 4.2, 4.3, 4.8 and 4.10):
the privacy rename and its six actions, the plate readings and places of a video, the following tables, the burned
copies, the downgrade, and the models and registries that must match.

The expectations are written in ``tests/db/_privacy_reads_plan.py`` from the plan, never read from the revision. What
needs a server (the SQL running, the policies refusing, the models equal to the migrated schema, the plans of the
reads, the refusals of the checks) is ``tests/db/test_migration_0082.py``, pending the wave run.
"""

from __future__ import annotations

import importlib
import io
import re
from functools import cache
from pathlib import Path

import _privacy_reads_plan as plan  # tests/db is put on the path by tests/storage/conftest.py
import pytest
from _schema_head import HEAD
from _storage_render import create_table_columns, create_tables
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.base import Base
from src.db.migrations.schema_0076 import changes as renamed_0076
from src.db.models import analysis, boxes, library_video, outbound
from src.db.models.following import ALERT_STATES, IDENTITY_KINDS
from src.db.models.library_advanced import PrivacyPolicy
from src.db.schema_check import code_head
from src.db.table_use import TABLE_USE
from src.domain import photo_refresh
from src.domain.privacy_display import ACTION_COLUMNS, ACTION_ORDER
from src.services.erasure import catalogue


MODULE = 'src.db.migrations.versions.0082_privacy_and_video_reads'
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


def _flat(sql: str) -> str:
    return ' '.join(sql.split())


def test_the_revision_chains_on_0081_and_a_later_one_may_follow() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0082_privacy_and_video_reads'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0081_plate_lookalike_keys'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision in named
    assert code_head() == HEAD


def test_every_new_table_is_created_once_with_the_columns_of_the_plan_in_order() -> None:
    created = create_tables(upgrade_sql())
    assert set(created) == plan.TABLES
    for table, columns in plan.COLUMNS.items():
        assert create_table_columns(created[table]) == list(columns), table


def test_the_tables_are_created_after_the_tables_they_reference_and_dropped_the_other_way() -> None:
    up = upgrade_sql()
    order = [up.index(f'CREATE TABLE {t} (') for t in ('still_box_texts', 'following_alerts')]
    assert order == sorted(order)
    assert up.index('CREATE TABLE following_alerts (') < up.index(
        'CREATE TABLE following_alert_sightings ('
    )
    assert up.index('ALTER TABLE video_still_boxes ADD COLUMN') < up.index(
        'CREATE TABLE still_box_texts ('
    )
    down = downgrade_sql()
    assert down.index('DROP TABLE IF EXISTS outbound_copies') < down.index(
        'DROP TABLE IF EXISTS following_known'
    )
    assert down.index('DROP TABLE IF EXISTS following_alert_sightings') < down.index(
        'DROP TABLE IF EXISTS following_alerts'
    )
    assert down.index('DROP TABLE IF EXISTS following_alerts') < down.index(
        'DROP COLUMN IF EXISTS best_still_box_key'
    )


def test_every_new_table_is_project_scoped_with_the_forced_policy() -> None:
    up = upgrade_sql()
    for table, policy in plan.POLICIES:
        assert f'ALTER TABLE {table} ENABLE ROW LEVEL SECURITY' in up
        assert f'ALTER TABLE {table} FORCE ROW LEVEL SECURITY' in up
        assert f'CREATE POLICY {policy} ON {table} FOR ALL' in up
        assert 'project_id uuid NOT NULL' in create_tables(up)[table]


def test_the_foreign_keys_and_their_delete_rules_are_the_plans() -> None:
    up = upgrade_sql()
    created = create_tables(up)
    actions = {'c': ' ON DELETE CASCADE', 'n': ' ON DELETE SET NULL', 'a': ''}
    for table, column, referenced, action in plan.FOREIGN_KEYS:
        if table in created:
            text = created[table]
        else:  # a column added to a table that exists: its constraint is a statement of its own
            text = up
        found = re.search(
            rf'FOREIGN KEY \({column}(?:, \w+)?\) REFERENCES {referenced} ?\(\w+(?:, \w+)?\)'
            rf'( ON DELETE (?:CASCADE|SET NULL))?',
            text,
        )
        assert found, (table, column)
        assert (found.group(1) or '') == actions[action], (table, column)


def test_the_checks_are_named_and_their_lists_are_the_plans() -> None:
    up = _flat(upgrade_sql())
    renamed = 'ck_privacy_policies_plate_mode'  # the old check of ``mode``, renamed with its table
    for name in plan.NAMED_CHECKS - {renamed}:
        assert re.search(rf'CONSTRAINT {name} CHECK', up), name
    assert f'RENAME CONSTRAINT ck_plate_text_policies_mode TO {renamed}' in up

    def listed(check: str) -> tuple[str, ...]:
        found = re.search(rf'{check} CHECK \((?:[^;]*?)IN \(([^)]*)\)', up)
        assert found, check
        return tuple(re.findall(r"'([^']*)'", found.group(1)))

    assert listed('ck_still_box_texts_reader') == plan.READERS
    assert listed('ck_following_alerts_identity_kind') == plan.IDENTITY_KINDS
    assert listed('ck_following_alerts_state') == plan.ALERT_STATES
    assert listed('ck_outbound_copies_part') == plan.COPY_PARTS
    assert listed('ck_outbound_copies_state') == plan.COPY_STATES
    assert listed('ck_outbound_copies_styles') == plan.COPY_STYLES
    assert "box_digest ~ '^[0-9a-f]{64}$'" in up
    assert "(part = 'video') = (ledger_stamp IS NOT NULL)" in up
    assert "(state = 'failed') = (reason IS NOT NULL)" in up
    assert "fallback IS NULL OR (method = 'full' AND fallback IN (" in up
    assert re.search(r'cardinality\(sample_boxes\) %+ 5 = 0', up)


def test_the_indexes_are_the_plans() -> None:
    up = _flat(upgrade_sql())
    for name in (plan.PARTIAL_INDEXES | plan.PLAIN_INDEXES) - {'ix_box_state_text_key'}:
        assert re.search(rf'CREATE INDEX IF NOT EXISTS {name} ON', up), name
    assert 'ix_box_state_text_key' not in up  # revision 0081 builds it
    assert (
        'CREATE INDEX IF NOT EXISTS ix_video_still_boxes_key_trgm ON video_still_boxes '
        'USING gin (project_id, text_key public.gin_trgm_ops) WHERE text_key IS NOT NULL'
    ) in up
    assert ('USING gist (point(best_lon, best_lat)) WHERE best_lat IS NOT NULL') in up
    assert (
        'CREATE INDEX IF NOT EXISTS ix_analysis_ledger_video_done ON analysis_ledger '
        "(project_id, updated_at, photo_key) WHERE kind IN ('video_track_places', 'video_object_reads') "
        "AND state = 'done'"
    ) in up
    for unique in plan.UNIQUE_CONSTRAINTS:
        assert f'CONSTRAINT {unique} UNIQUE' in up, unique


def test_the_privacy_row_is_renamed_in_place_and_gains_six_actions_that_default_to_show() -> None:
    up = _flat(upgrade_sql())
    assert 'ALTER TABLE plate_text_policies RENAME TO privacy_policies;' in up
    assert (
        'ALTER TABLE privacy_policies RENAME CONSTRAINT ck_plate_text_policies_mode TO ck_privacy_policies_plate_mode;'
        in up
    )
    assert (
        'ALTER TRIGGER plate_text_policies_updated_by ON privacy_policies RENAME TO privacy_policies_updated_by;'
        in up
    )
    assert (
        'ALTER POLICY p_plate_text_policies_project ON privacy_policies RENAME TO p_privacy_policies_project;'
        in up
    )
    assert 'ALTER TABLE privacy_policies RENAME COLUMN mode TO plate_mode;' in up
    for column in plan.ACTION_COLUMNS:
        assert f"ADD COLUMN IF NOT EXISTS {column} text NOT NULL DEFAULT 'show'" in up
        assert f"ck_privacy_policies_{column} CHECK ({column} IN ('show', 'blur', 'hide'))" in up
    # the rename and the column are not guarded away on a rerun
    assert "IF to_regclass('plate_text_policies') IS NOT NULL" in up
    assert up.index('RENAME TO privacy_policies') < up.index('RENAME COLUMN mode')


def test_the_old_side_of_the_rename_is_where_revision_0076_left_the_table() -> None:
    from src.db.migrations.schema_0082 import privacy

    assert privacy.TABLE[0] == renamed_0076.TABLE[1]
    assert {old for old, _ in privacy.CONSTRAINTS} == {new for _, new in renamed_0076.CONSTRAINTS}
    assert privacy.TRIGGER[0] == renamed_0076.TRIGGER[1]
    assert privacy.POLICY[0] == renamed_0076.POLICY[1]
    assert privacy.ACTIONS == ACTION_ORDER
    assert tuple(ACTION_COLUMNS.values()) == privacy.ACTION_COLUMNS


def test_the_still_box_columns_the_region_source_and_the_generated_keys() -> None:
    up = _flat(upgrade_sql())
    assert (
        "ck_video_still_boxes_source CHECK (source IN ('object', 'pose', 'open_vocab', 'region')) NOT VALID"
        in up
    )
    assert 'ALTER TABLE video_still_boxes VALIDATE CONSTRAINT ck_video_still_boxes_source' in up
    assert "(source = 'region') = (parent_still_box_key IS NOT NULL)" in up
    assert "text IS NULL OR source = 'region'" in up
    assert '(text IS NULL) = (text_fold IS NULL)' in up
    assert ('text_key text GENERATED ALWAYS AS (txt.lookalike_key(text_fold)) STORED') in up
    assert (
        'text_del_keys text[] GENERATED ALWAYS AS (txt.deletion_keys(txt.lookalike_key(text_fold), 2)) STORED'
    ) in up
    # one statement for every column, so the stored columns rewrite the table once
    assert (
        up.count('ALTER TABLE video_still_boxes ADD COLUMN IF NOT EXISTS parent_still_box_key') == 1
    )
    for column in plan.ADDED_COLUMNS['video_still_boxes']:
        assert f'ADD COLUMN IF NOT EXISTS {column} ' in up, column
    for column in plan.ADDED_COLUMNS['video_object_tracks']:
        assert f'ADD COLUMN IF NOT EXISTS {column} ' in up, column
    assert 'ADD COLUMN IF NOT EXISTS start_utc timestamptz NULL' in up
    assert 'best_lat double precision NULL' in up


def test_the_two_ledger_kinds_widen_the_analyser_list_and_narrow_not_valid() -> None:
    up = _flat(upgrade_sql())
    down = _flat(downgrade_sql())
    added = re.search(
        r'ALTER TABLE analysers ADD CONSTRAINT ck_analysers_kind CHECK \(([^;]*?)\) NOT VALID', up
    )
    assert added
    for kind in plan.NEW_ANALYSER_KINDS:
        assert f"'{kind}'" in added.group(1)
    assert 'ALTER TABLE analysers VALIDATE CONSTRAINT ck_analysers_kind' in up
    returned = re.search(
        r'ALTER TABLE analysers ADD CONSTRAINT ck_analysers_kind CHECK \(([^;]*?)\) NOT VALID', down
    )
    assert returned
    for kind in plan.NEW_ANALYSER_KINDS:
        assert f"'{kind}'" not in returned.group(1)
    assert 'VALIDATE CONSTRAINT ck_analysers_kind' not in down
    assert tuple(re.findall(r"'([^']*)'", added.group(1))) == tuple(
        analysis.ANALYSER_KINDS[:-2]
    )  # 0085 appends two kinds


def test_the_downgrade_deletes_the_region_rows_before_the_source_list_narrows() -> None:
    down = _flat(downgrade_sql())
    assert "DELETE FROM video_still_boxes WHERE source = 'region'" in down
    assert down.index("DELETE FROM video_still_boxes WHERE source = 'region'") < down.index(
        "ck_video_still_boxes_source CHECK (source IN ('object', 'pose', 'open_vocab')) NOT VALID"
    )
    assert down.index('DROP TABLE IF EXISTS still_box_texts') < down.index(
        "DELETE FROM video_still_boxes WHERE source = 'region'"
    )
    assert 'ALTER TABLE privacy_policies RENAME COLUMN plate_mode TO mode;' in down
    assert 'ALTER TABLE privacy_policies RENAME TO plate_text_policies;' in down
    assert down.index('DROP COLUMN IF EXISTS face_in_app') < down.index(
        'RENAME COLUMN plate_mode TO mode'
    )


# --- the models ---------------------------------------------------------------------------------


def test_the_models_carry_the_columns_of_the_plan_in_order() -> None:
    for table, columns in plan.COLUMNS.items():
        assert [c.name for c in Base.metadata.tables[table].columns] == list(columns), table
    for table in ('video_still_boxes', 'video_object_tracks', 'privacy_policies'):
        names = [c.name for c in Base.metadata.tables[table].columns]
        assert tuple(names[-len(plan.ADDED_COLUMNS[table]) :]) == plan.ADDED_COLUMNS[table], table
    assert PrivacyPolicy.__tablename__ == 'privacy_policies'
    assert 'plate_mode' in Base.metadata.tables['privacy_policies'].c
    assert 'mode' not in Base.metadata.tables['privacy_policies'].c


def test_the_model_lists_are_the_lists_of_the_plan() -> None:
    assert library_video.STILL_BOX_SOURCES == plan.SOURCES
    assert library_video.STILL_BOX_READERS == plan.READERS
    assert boxes.TEXT_TIERS == ('confident', 'partial', 'none')
    assert IDENTITY_KINDS == plan.IDENTITY_KINDS
    assert ALERT_STATES == plan.ALERT_STATES
    assert outbound.COPY_PARTS == plan.COPY_PARTS
    assert outbound.COPY_STATES == plan.COPY_STATES
    assert outbound.COPY_METHODS == plan.COPY_METHODS
    assert outbound.BURN_FALLBACKS == plan.BURN_FALLBACKS
    assert outbound.COPY_STYLES == plan.COPY_STYLES
    assert len(outbound.COPY_STYLES) == 9
    assert (
        tuple(analysis.ANALYSER_KINDS[-4:-2]) == plan.NEW_ANALYSER_KINDS
    )  # 0085 appends two after them


def test_the_migration_lists_equal_the_model_lists() -> None:
    from src.db.migrations.schema_0082 import outbound as frozen_outbound, video

    assert frozen_outbound.COPY_PARTS == outbound.COPY_PARTS
    assert frozen_outbound.COPY_STATES == outbound.COPY_STATES
    assert frozen_outbound.COPY_METHODS == outbound.COPY_METHODS
    assert frozen_outbound.BURN_FALLBACKS == outbound.BURN_FALLBACKS
    assert frozen_outbound.COPY_STYLES == outbound.COPY_STYLES
    assert video.STILL_BOX_SOURCES_0082 == library_video.STILL_BOX_SOURCES
    assert video.STILL_BOX_READERS == library_video.STILL_BOX_READERS
    assert tuple(analysis.ANALYSER_KINDS[:-2]) == video.ANALYSER_KINDS_0082


def test_the_model_indexes_and_checks_are_the_plans() -> None:
    wanted = {*plan.PARTIAL_INDEXES, *plan.PLAIN_INDEXES} - {'ix_still_box_texts_project_id'}
    modelled = {i.name for t in Base.metadata.tables.values() for i in t.indexes}
    assert wanted <= modelled, sorted(wanted - modelled)
    checks = {c.name for t in Base.metadata.tables.values() for c in t.constraints if c.name}
    assert checks >= plan.NAMED_CHECKS, sorted(plan.NAMED_CHECKS - checks)
    uniques = {c.name for t in Base.metadata.tables.values() for c in t.constraints if c.name}
    assert uniques >= plan.UNIQUE_CONSTRAINTS


# --- the registries ----------------------------------------------------------------------------


@pytest.mark.parametrize('table', sorted(plan.TABLES))
def test_every_new_table_is_in_the_registries(table: str) -> None:
    assert table in TABLE_USE
    assert len(TABLE_USE[table]) == 3
    assert table in catalogue.tables()
    assert table in photo_refresh.REFRESH_POLICY


def test_the_refresh_decisions_say_why() -> None:
    p = photo_refresh.REFRESH_POLICY
    assert (
        p['outbound_copies'] == 'keep'
    )  # the key holds the content digest: an edited file makes a new key
    assert p['following_known'] == 'keep'
    assert {p['still_box_texts'], p['following_alerts'], p['following_alert_sightings']} == {'na'}
    assert 'privacy_policies' not in p  # a project row, not a photo's


def test_the_catalogue_reaches_the_new_tables_the_way_the_models_cascade() -> None:
    reach = {(e.table, e.column, e.reach, e.via) for e in catalogue.CATALOGUE}
    assert ('still_box_texts', 'still_box_key', 'cascade', 'video_still_boxes') in reach
    assert ('following_alert_sightings', 'photo_key', 'cascade', 'video_object_tracks') in reach
    assert ('following_alerts', 'cover_still_box_key', 'set_null', 'video_still_boxes') in reach
    assert ('outbound_copies', 'photo_key', 'cascade', 'photos') in reach
    assert {
        'still_box_texts',
        'following_alert_sightings',
        'outbound_copies',
    } <= catalogue.cascade_tables()
    assert not {'following_alerts', 'following_known'} & catalogue.cascade_tables()
