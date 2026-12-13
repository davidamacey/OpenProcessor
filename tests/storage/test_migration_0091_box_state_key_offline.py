"""Revision 0091_box_state_text_key with no database (plan 15 section 4.6): the stored look-alike key of
``box_state``, its index, the downgrade, and the model that must match.

The expectations are written out here, never read from the revision. What needs a server (the SQL running, the model
equal to the migrated schema, the plan of the read as the application role) is ``tests/db/test_migrations.py``,
``tests/db/test_migration_0091.py`` and ``tests/db/test_privacy_reads_plans.py``, pending the wave run.
"""

from __future__ import annotations

import importlib
import io
import re
from functools import cache
from pathlib import Path

from _schema_head import HEAD  # tests/db is put on the path by tests/storage/conftest.py
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.base import Base
from src.db.schema_check import code_head


MODULE = 'src.db.migrations.versions.0091_box_state_text_key'
VERSIONS = Path('src/db/migrations/versions')


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return ' '.join(buffer.getvalue().split())


@cache
def upgrade_sql() -> str:
    return _render('upgrade')


@cache
def downgrade_sql() -> str:
    return _render('downgrade')


def test_the_revision_chains_on_0090_and_is_the_one_head() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0091_box_state_text_key' == HEAD
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0090_export_template_kind'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision in named
    assert code_head() == HEAD


def test_the_key_is_a_stored_generated_column_added_before_its_index() -> None:
    up = upgrade_sql()
    column = (
        'ALTER TABLE box_state ADD COLUMN IF NOT EXISTS text_key text '
        'GENERATED ALWAYS AS (txt.lookalike_key(text_fold)) STORED'
    )
    index = (
        'CREATE INDEX CONCURRENTLY ix_box_state_text_key ON box_state (project_id, text_key) '
        'WHERE text_key IS NOT NULL'
    )
    assert column in up
    assert index in up
    assert up.index(column) < up.index(index)
    assert "SET LOCAL lock_timeout = '60s'" in up
    assert up.index("SET LOCAL lock_timeout = '60s'") < up.index(column)


def test_the_expression_index_of_0081_is_dropped_by_the_build_of_the_new_one() -> None:
    up = upgrade_sql()
    assert 'DROP INDEX CONCURRENTLY IF EXISTS ix_box_state_text_key' in up
    assert up.index('DROP INDEX CONCURRENTLY IF EXISTS ix_box_state_text_key') < up.index(
        'CREATE INDEX CONCURRENTLY ix_box_state_text_key'
    )


def test_the_downgrade_puts_the_expression_index_back_then_drops_the_column() -> None:
    down = downgrade_sql()
    expression = (
        'CREATE INDEX CONCURRENTLY ix_box_state_text_key ON box_state '
        '(project_id, txt.lookalike_key(text_fold)) WHERE text_fold IS NOT NULL'
    )
    assert expression in down
    assert 'ALTER TABLE box_state DROP COLUMN IF EXISTS text_key' in down
    assert down.index(expression) < down.index('DROP COLUMN IF EXISTS text_key')


def test_the_revision_names_no_live_constant_it_could_follow() -> None:
    text = (Path('src/db/migrations/schema_0091') / 'changes.py').read_text()
    assert 'src.db.models' not in text
    assert 'src.domain' not in text, 'a released revision keeps what it did: names are written out'


def test_the_model_column_is_the_stored_generated_key_and_its_index_is_on_the_column() -> None:
    table = Base.metadata.tables['box_state']
    column = table.columns['text_key']
    assert column.computed is not None
    assert column.computed.persisted
    assert str(column.computed.sqltext) == 'txt.lookalike_key(text_fold)'
    index = next(i for i in table.indexes if i.name == 'ix_box_state_text_key')
    assert [c.name for c in index.columns] == ['project_id', 'text_key']
    assert str(index.dialect_options['postgresql']['where']) == 'text_key IS NOT NULL'
