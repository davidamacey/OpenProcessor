"""Revision 0085_culling_faces_and_focus with no database (plan 17 section 3.4 and 6, card CQ1): the two scores that
replace ``faces.eyes_open``, the face counts and focus grids tables, the wider kind and reason lists, the downgrade,
and the models and registries that must match.

The expectations are written in ``tests/db/_culling_plan.py`` from the plan, never read from the revision. What needs
a server (the SQL running, the models equal to the migrated schema, the plans of the reads, the erasure of a photo)
is ``tests/db/test_migrations.py``, ``tests/db/test_schema_matches_plan.py`` and ``tests/db/test_culling_schema_db.py``,
pending the wave run.
"""

from __future__ import annotations

import importlib
import io
import re
from functools import cache
from pathlib import Path

import _culling_plan as plan  # tests/db is put on the path by tests/storage/conftest.py
import pytest
from _schema_head import HEAD
from _storage_render import create_table_columns, create_tables
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.base import Base
from src.db.models import analysis, near_dup
from src.db.models.gallery import PhotoFaceTrait, PhotoFocusGrid
from src.db.models.items import Face
from src.db.repos.results import RESULT_SPECS
from src.db.schema_check import code_head
from src.db.table_use import TABLE_USE
from src.domain import photo_refresh
from src.services.erasure import catalogue


MODULE = 'src.db.migrations.versions.0085_culling_faces_and_focus'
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


def test_the_revision_chains_on_0084_and_is_followed_by_the_head() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0085_culling_faces_and_focus'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0084_photo_library_preset'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision in named
    # 0086 and later chain on it: the head of the code reaches 0085 through the later down_revisions
    assert code_head() == HEAD != module.revision
    revision = code_head()
    while revision != module.revision:
        revision = importlib.import_module(f'src.db.migrations.versions.{revision}').down_revision


def test_the_new_tables_are_created_once_with_the_columns_of_the_plan_in_order() -> None:
    created = create_tables(upgrade_sql())
    assert set(created) == plan.TABLES
    for table, columns in plan.COLUMNS.items():
        assert create_table_columns(created[table]) == list(columns), table


def test_the_new_tables_are_project_scoped_with_the_forced_policy() -> None:
    up = upgrade_sql()
    created = create_tables(up)
    for table, policy in plan.POLICIES:
        assert f'ALTER TABLE {table} ENABLE ROW LEVEL SECURITY' in up
        assert f'ALTER TABLE {table} FORCE ROW LEVEL SECURITY' in up
        assert f'CREATE POLICY {policy} ON {table} FOR ALL' in up
        assert 'project_id uuid NOT NULL' in created[table]
        assert 'photo_key bigint NOT NULL' in created[table]
        assert 'analyser_id integer NOT NULL' in created[table]


def test_the_foreign_keys_and_their_delete_rules_are_the_plans() -> None:
    created = create_tables(upgrade_sql())
    actions = {'c': ' ON DELETE CASCADE', 'n': ' ON DELETE SET NULL', 'a': ''}
    for table, column, referenced, action in plan.FOREIGN_KEYS:
        found = re.search(
            rf'FOREIGN KEY \({column}\) REFERENCES {referenced} ?\(\w+\)( ON DELETE (?:CASCADE|SET NULL))?',
            created[table],
        )
        assert found, (table, column)
        assert (found.group(1) or '') == actions[action], (table, column)
    assert 'CONSTRAINT pk_photo_face_traits PRIMARY KEY (photo_key)' in created['photo_face_traits']
    assert 'CONSTRAINT pk_photo_focus_grids PRIMARY KEY (photo_key)' in created['photo_focus_grids']


def test_the_checks_are_named_and_say_what_the_plan_says() -> None:
    up = _flat(upgrade_sql())
    for name in plan.NAMED_CHECKS:
        assert re.search(rf'CONSTRAINT {name} CHECK', up), name
    assert 'eyes_closed IS NULL OR eyes_closed BETWEEN 0 AND 1' in up
    assert 'smile IS NULL OR smile BETWEEN 0 AND 1' in up
    assert 'judged_faces >= 0' in up
    assert 'closed_faces BETWEEN 0 AND judged_faces' in up
    assert 'smiling_faces BETWEEN 0 AND judged_faces' in up
    assert 'cols BETWEEN 1 AND 32 AND rows BETWEEN 1 AND 32' in up
    assert 'octet_length(grid) = cols * rows' in up
    assert 'grid bytea NOT NULL' in up


def test_the_partial_indexes_are_the_plans() -> None:
    up = _flat(upgrade_sql())
    for name, where in (
        ('ix_photo_face_traits_closed', 'closed_faces > 0'),
        ('ix_photo_face_traits_open', 'judged_faces > 0 AND closed_faces = 0'),
        ('ix_photo_face_traits_smiling', 'smiling_faces > 0'),
    ):
        assert (
            f'CREATE INDEX IF NOT EXISTS {name} ON photo_face_traits (project_id, photo_key) WHERE {where}'
            in up
        ), name
    for name in plan.PLAIN_INDEXES:
        assert re.search(rf'CREATE INDEX IF NOT EXISTS {name} ON \w+ \(project_id\)', up), name


def test_the_faces_lose_eyes_open_and_gain_two_scores_without_a_rewrite() -> None:
    up = _flat(upgrade_sql())
    assert 'ALTER TABLE faces DROP COLUMN IF EXISTS eyes_open' in up
    assert (
        'ALTER TABLE faces ADD COLUMN IF NOT EXISTS eyes_closed real NULL, '
        'ADD COLUMN IF NOT EXISTS smile real NULL'
    ) in up
    assert "SET LOCAL lock_timeout = '60s'" in up
    assert up.index("SET LOCAL lock_timeout = '60s'") < up.index('ALTER TABLE faces')


def test_the_kind_and_reason_lists_widen_and_validate() -> None:
    up = _flat(upgrade_sql())
    kinds = re.search(
        r'ALTER TABLE analysers ADD CONSTRAINT ck_analysers_kind CHECK \(([^;]*?)\) NOT VALID', up
    )
    assert kinds
    assert tuple(re.findall(r"'([^']*)'", kinds.group(1))) == tuple(analysis.ANALYSER_KINDS)
    for kind in plan.NEW_ANALYSER_KINDS:
        assert f"'{kind}'" in kinds.group(1)
    assert 'ALTER TABLE analysers VALIDATE CONSTRAINT ck_analysers_kind' in up
    reasons = re.search(
        r'ALTER TABLE near_dup_groups ADD CONSTRAINT ck_near_dup_groups_reason CHECK \(([^;]*?)\) NOT VALID',
        up,
    )
    assert reasons
    assert tuple(re.findall(r"'([^']*)'", reasons.group(1))) == plan.STACK_REASONS
    assert 'ALTER TABLE near_dup_groups VALIDATE CONSTRAINT ck_near_dup_groups_reason' in up


def test_the_downgrade_mirrors_every_step() -> None:
    down = _flat(downgrade_sql())
    assert 'ALTER TABLE faces ADD COLUMN IF NOT EXISTS eyes_open boolean NULL' in down
    assert 'DROP COLUMN IF EXISTS eyes_closed' in down
    assert 'DROP COLUMN IF EXISTS smile' in down
    assert 'DROP TABLE IF EXISTS photo_face_traits' in down
    assert 'DROP TABLE IF EXISTS photo_focus_grids' in down
    # an analyser row is immutable and may be named by a ledger row, so the old list returns NOT VALID
    old_kinds = re.search(
        r'ALTER TABLE analysers ADD CONSTRAINT ck_analysers_kind CHECK \(([^;]*?)\) NOT VALID', down
    )
    assert old_kinds
    for kind in plan.NEW_ANALYSER_KINDS:
        assert f"'{kind}'" not in old_kinds.group(1)
    assert 'VALIDATE CONSTRAINT ck_analysers_kind' not in down
    # a raw-pair stack reads as an edited copy under the old list (the same rule, plan 17 section 7)
    assert "UPDATE near_dup_groups SET reason = 'edited_copy' WHERE reason = 'raw_pair'" in down
    assert down.index("SET reason = 'edited_copy'") < down.index(
        'ADD CONSTRAINT ck_near_dup_groups_reason'
    )
    old_reasons = re.search(
        r'ALTER TABLE near_dup_groups ADD CONSTRAINT ck_near_dup_groups_reason CHECK \(([^;]*?)\)',
        down,
    )
    assert old_reasons
    assert tuple(re.findall(r"'([^']*)'", old_reasons.group(1))) == plan.STACK_REASONS[:-1]


def test_the_revision_names_no_live_constant_it_could_follow() -> None:
    text = (Path('src/db/migrations/schema_0085') / 'changes.py').read_text()
    assert 'src.db.models' not in text, (
        'a released revision keeps what it did: names are written out'
    )


# --- the models ---------------------------------------------------------------------------------


def test_the_models_carry_the_columns_of_the_plan_in_order() -> None:
    for table, columns in plan.COLUMNS.items():
        assert [c.name for c in Base.metadata.tables[table].columns] == list(columns), table
    faces = [c.name for c in Base.metadata.tables['faces'].columns]
    assert 'eyes_open' not in faces
    assert tuple(faces[-2:]) == plan.ADDED_COLUMNS['faces']
    assert Face.__tablename__ == 'faces'
    assert PhotoFaceTrait.__tablename__ == 'photo_face_traits'
    assert PhotoFocusGrid.__tablename__ == 'photo_focus_grids'


def test_the_model_lists_are_the_lists_of_the_plan() -> None:
    assert tuple(analysis.ANALYSER_KINDS[-2:]) == plan.NEW_ANALYSER_KINDS
    assert tuple(near_dup.STACK_REASONS) == plan.STACK_REASONS


def test_the_migration_lists_equal_the_model_lists() -> None:
    from src.db.migrations.schema_0085 import changes

    assert tuple(analysis.ANALYSER_KINDS) == changes.ANALYSER_KINDS_0085
    assert tuple(near_dup.STACK_REASONS) == changes.STACK_REASONS_0085


def test_the_model_indexes_and_checks_are_the_plans() -> None:
    wanted = {*plan.PARTIAL_INDEXES, *plan.PLAIN_INDEXES} - {
        'ix_photo_face_traits_project_id',
        'ix_photo_focus_grids_project_id',
    }
    modelled = {i.name for t in Base.metadata.tables.values() for i in t.indexes}
    assert wanted <= modelled, sorted(wanted - modelled)
    checks = {c.name for t in Base.metadata.tables.values() for c in t.constraints if c.name}
    assert checks >= plan.NAMED_CHECKS, sorted(plan.NAMED_CHECKS - checks)


# --- the registries ----------------------------------------------------------------------------


@pytest.mark.parametrize('table', sorted(plan.TABLES))
def test_every_new_table_is_in_the_registries(table: str) -> None:
    assert table in TABLE_USE
    assert len(TABLE_USE[table]) == 3
    assert table in catalogue.tables()
    assert table in catalogue.cascade_tables()
    assert table in RESULT_SPECS
    assert RESULT_SPECS[table].key == ('photo_key',)
    assert photo_refresh.REFRESH_POLICY[table] == 'rederive'


def test_the_catalogue_reaches_both_tables_through_the_photo_cascade() -> None:
    reach = {(e.table, e.column, e.reach, e.via) for e in catalogue.CATALOGUE}
    assert ('photo_face_traits', 'photo_key', 'cascade', 'photos') in reach
    assert ('photo_focus_grids', 'photo_key', 'cascade', 'photos') in reach
