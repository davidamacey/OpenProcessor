"""Revision 0061_video_start_offset rendered to SQL with no database (lane c-remuxoffset): the column that keeps where a
video's presentation starts on its container's timeline, and the model with the same column (offline)."""

from __future__ import annotations

import importlib
import io
from typing import TYPE_CHECKING, cast

from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.models.library import LibraryVideo


if TYPE_CHECKING:
    from sqlalchemy import Table

MODULE = 'src.db.migrations.versions.0061_video_start_offset'


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return ' '.join(buffer.getvalue().split())


def test_the_revision_follows_the_triton_model_residency_and_the_relist_index_follows_it() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0061_video_start_offset'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0060_triton_model_residency'
    following = importlib.import_module('src.db.migrations.versions.0062_reindex_relist_index')
    assert following.down_revision == module.revision


def test_the_upgrade_adds_one_checked_nullable_column_to_the_videos() -> None:
    sql = _render('upgrade')
    assert 'ALTER TABLE library_videos ADD COLUMN IF NOT EXISTS start_offset_s real' in sql
    assert 'DROP CONSTRAINT IF EXISTS ck_library_videos_start_offset_s' in sql, (
        'a re-run over a finished revision'
    )
    assert 'start_offset_s IS NULL OR start_offset_s >= 0' in sql
    assert 'NOT NULL' not in sql, 'NULL is the stored answer for a file whose boxes were not read'
    assert 'DEFAULT' not in sql


def test_the_downgrade_drops_the_column_and_its_check() -> None:
    sql = _render('downgrade')
    assert 'DROP COLUMN start_offset_s' in sql


def test_the_model_carries_the_column_and_the_check() -> None:
    table = cast('Table', LibraryVideo.__table__)
    assert table.columns['start_offset_s'].nullable
    assert 'ck_library_videos_start_offset_s' in {c.name for c in table.constraints}
