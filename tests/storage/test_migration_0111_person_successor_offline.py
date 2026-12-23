"""Revision 0111_person_successor with no database: one nullable column with its foreign key and partial index.
The round trip on a real database is ``tests/db/test_migrations.py`` (``-m db``)."""

from __future__ import annotations

import importlib
import io

import _storage_plan as plan  # tests/db is put on the path by tests/storage/conftest.py
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import BigInteger

from src.db.base import Base


MODULE = 'src.db.migrations.versions.0111_person_successor'


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return ' '.join(buffer.getvalue().split())


def test_the_revision_follows_0110() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0111_person_successor'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0110_served_names'


def test_the_upgrade_adds_the_column_its_key_and_its_index_and_the_downgrade_drops_it() -> None:
    up = _render('upgrade')
    assert 'ALTER TABLE entities ADD COLUMN IF NOT EXISTS successor_key BIGINT;' in up
    assert (
        'ADD CONSTRAINT fk_entities_successor_key_entities FOREIGN KEY(successor_key) '
        'REFERENCES entities (entity_key) ON DELETE SET NULL;' in up
    )
    assert (
        'CREATE INDEX IF NOT EXISTS ix_entities_successor_key ON entities (successor_key) '
        'WHERE successor_key IS NOT NULL;' in up
    )
    assert 'ALTER TABLE entities DROP COLUMN successor_key;' in _render('downgrade')


def test_the_model_holds_the_column_and_its_index() -> None:
    table = Base.metadata.tables['entities']
    assert (table.columns.keys()[-1],) == plan.ADDED_COLUMNS_0111['entities']
    assert table.c.successor_key.nullable
    assert isinstance(table.c.successor_key.type, BigInteger)
    assert {i.name for i in table.indexes} >= plan.FOREIGN_KEY_INDEXES_0111
