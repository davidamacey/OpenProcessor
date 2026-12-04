"""Revision 0043_place_parents rendered to SQL with no database: one nullable column on ``geo_places``."""

from __future__ import annotations

import importlib
import io
import re

from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.base import Base


MODULE = 'src.db.migrations.versions.0043_place_parents'


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return buffer.getvalue()


def test_the_revision_follows_the_video_sweeps_revision() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0043_place_parents'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0042_video_sweeps'


def test_the_upgrade_adds_one_nullable_column_with_no_default_key_or_index() -> None:
    sql = _render('upgrade')
    assert re.findall(r'ALTER TABLE [^;]*;', sql) == [
        'ALTER TABLE geo_places ADD COLUMN parent_geonames_id INTEGER;'
    ]
    assert 'INDEX' not in sql
    assert 'REFERENCES' not in sql


def test_the_downgrade_drops_it() -> None:
    assert re.findall(r'ALTER TABLE [^;]*;', _render('downgrade')) == [
        'ALTER TABLE geo_places DROP COLUMN parent_geonames_id;'
    ]


def test_the_model_carries_the_column_last() -> None:
    columns = Base.metadata.tables['geo_places'].columns
    assert list(columns.keys())[-1] == 'parent_geonames_id'
    assert columns['parent_geonames_id'].nullable
