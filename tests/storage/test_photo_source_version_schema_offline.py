"""Revision 0045_photo_source_version rendered to SQL with no database: one nullable column on ``photos``."""

from __future__ import annotations

import importlib
import io
import re

from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.base import Base


MODULE = 'src.db.migrations.versions.0045_photo_source_version'


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return buffer.getvalue()


def test_the_revision_follows_the_place_aliases_revision() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0045_photo_source_version'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0044_place_aliases'


def test_the_upgrade_adds_one_nullable_column_with_no_default_data_step_or_index() -> None:
    sql = _render('upgrade')
    assert re.findall(r'[A-Z]+ [^;]*;', sql) == [
        'ALTER TABLE photos ADD COLUMN source_version TEXT;'
    ]
    assert 'INDEX' not in sql
    assert 'DEFAULT' not in sql


def test_the_downgrade_drops_it() -> None:
    assert re.findall(r'[A-Z]+ [^;]*;', _render('downgrade')) == [
        'ALTER TABLE photos DROP COLUMN source_version;'
    ]


def test_the_model_carries_the_column_last() -> None:
    columns = Base.metadata.tables['photos'].columns
    assert list(columns.keys())[-1] == 'source_version'
    assert columns['source_version'].nullable
    assert columns['source_version'].server_default is None


def test_the_storage_key_indexes_stay() -> None:
    names = {i.name for i in Base.metadata.tables['photos'].indexes}
    assert {'ix_photos_storage_key', 'ix_photos_storage_key_c'} <= names
