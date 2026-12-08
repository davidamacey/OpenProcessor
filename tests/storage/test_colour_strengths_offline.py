"""Revision 0047_colour_strengths rendered to SQL with no database, against the hand-written plan.

The expectations are in ``tests/db/_colour_plan.py``, never read from the models or the migration. What only a
server can answer (that the SQL runs on a fresh and on an installed database, that the old colours go) is in
``tests/db/test_colour_strengths_upgrade.py`` and the whole-schema comparisons.
"""

from __future__ import annotations

import importlib
import io
import re
from functools import cache

import _colour_plan as plan  # tests/db is put on the path by tests/storage/conftest.py
from _schema_head import HEAD
from _storage_render import create_table_columns, create_tables
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.base import Base
from src.db.migrations.schema_0024 import definer_reads
from src.db.migrations.schema_0047 import changes
from src.db.schema_check import code_head
from src.services.erasure import catalogue


MODULE = 'src.db.migrations.versions.0047_colour_strengths'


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


def test_the_revision_follows_the_phone_marks_and_is_the_head() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0047_colour_strengths'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0046_phone_marks_photo_content'
    assert code_head() == HEAD


def test_it_creates_the_one_planned_table_with_its_policy() -> None:
    sql = upgrade_sql()
    assert re.findall(r'^CREATE TABLE (\w+)', sql, flags=re.M) == ['photo_colours']
    created = create_tables(sql)['photo_colours']
    assert create_table_columns(created) == list(plan.COLUMNS['photo_colours'])
    assert 'PRIMARY KEY (photo_key, colour)' in created
    assert 'FOREIGN KEY (photo_key) REFERENCES photos(photo_key) ON DELETE CASCADE' in created
    assert 'colour smallint NOT NULL' in created
    assert 'strength real NOT NULL' in created
    assert 'ALTER TABLE photo_colours FORCE ROW LEVEL SECURITY;' in sql
    for _table, policy in plan.POLICIES:
        assert f'CREATE POLICY {policy} ON photo_colours FOR ALL' in sql
    for check in plan.NAMED_CHECKS:
        assert f'CONSTRAINT {check} CHECK' in created
    assert 'CHECK (colour BETWEEN 0 AND 10)' in created
    assert 'CHECK (strength > 0 AND strength <= 1)' in created


def test_the_ranked_index_leads_with_the_project_and_the_colour_and_orders_by_strength_descending() -> (
    None
):
    sql = upgrade_sql()
    assert (
        'CREATE INDEX ix_photo_colours_strength ON photo_colours '
        '(project_id, colour, strength DESC, photo_key DESC);'
    ) in sql
    assert 'CREATE INDEX ix_photo_colours_project_id ON photo_colours (project_id);' in sql
    assert set(re.findall(r'^CREATE INDEX (\w+) ', sql, flags=re.M)) == (
        plan.PLAIN_INDEXES | {'ix_photo_signals_no_colours'}
    )


def test_the_colours_leave_the_signals_row_and_every_old_row_reads_not_read() -> None:
    sql = upgrade_sql()
    steps = [
        'ALTER TABLE photo_signals ADD COLUMN colours_read boolean NOT NULL DEFAULT false;',
        'DROP INDEX ix_photo_signals_no_colours;',
        'DROP FUNCTION public.op_photos_with_colours(smallint[]);',
        'ALTER TABLE photo_signals DROP COLUMN colours;',
        (
            'CREATE INDEX ix_photo_signals_no_colours ON photo_signals (project_id, photo_key) '
            'WHERE NOT colours_read;'
        ),
    ]
    positions = [sql.index(step) for step in steps]
    assert positions == sorted(positions)
    assert not re.search(r'DELETE FROM|TRUNCATE|DROP TABLE', sql)
    assert 'photo_signals SET' not in sql, 'old-rule colors are not carried over'


def test_the_downgrade_puts_the_array_the_gin_index_and_the_function_back() -> None:
    down = downgrade_sql()
    assert down.index('DROP TABLE photo_colours;') < down.index(
        'ADD COLUMN colours smallint[] NULL'
    )
    assert 'ALTER TABLE photo_signals DROP COLUMN colours_read;' in down
    assert (
        'CREATE INDEX ix_photo_signals_colours ON photo_signals USING gin (project_id, colours);'
        in down
    )
    assert 'WHERE colours IS NULL;' in down
    assert 'CREATE OR REPLACE FUNCTION public.op_photos_with_colours(q_wanted smallint[])' in down
    assert 'REVOKE ALL ON FUNCTION public.op_photos_with_colours(smallint[]) FROM PUBLIC;' in down


def test_the_dropped_function_is_one_of_0024s_and_the_plan_names_it() -> None:
    assert {s.split('(')[0] for s in changes.DROPPED_FUNCTIONS} == plan.DROPPED_FUNCTIONS
    assert set(changes.DROPPED_FUNCTIONS) <= set(definer_reads.SIGNATURES)


def test_the_models_hold_the_planned_columns_and_indexes() -> None:
    colours = Base.metadata.tables['photo_colours']
    assert [c.name for c in colours.columns] != []
    assert sorted(c.name for c in colours.columns) == sorted(plan.COLUMNS['photo_colours'])
    signals = [c.name for c in Base.metadata.tables['photo_signals'].columns]
    assert signals[-1] == 'colours_read'
    assert 'colours' not in signals
    index_names = {
        i.name for t in ('photo_colours', 'photo_signals') for i in Base.metadata.tables[t].indexes
    }
    assert index_names >= plan.PLAIN_INDEXES
    assert not plan.DROPPED_PLAIN_INDEXES & index_names


def test_erasing_a_photo_reaches_its_colours_through_the_photo_key() -> None:
    reach = {(e.table, e.column, e.reach, e.via) for e in catalogue.CATALOGUE}
    assert ('photo_colours', 'photo_key', 'cascade', 'photos') in reach
