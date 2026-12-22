"""Revision 0109_music_analysis_attempted with no database: one nullable column, and the downgrade drops it.
The round trip on a real database is ``tests/db/test_migrations.py`` (``-m db``)."""

from __future__ import annotations

import importlib
import io

from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.base import Base


MODULE = 'src.db.migrations.versions.0109_music_analysis_attempted'


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return ' '.join(buffer.getvalue().split())


def test_the_revision_follows_0108() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0109_music_analysis_attempted'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0108_erasure_redrive'


def test_the_upgrade_adds_the_column_and_the_downgrade_drops_it() -> None:
    assert (
        'ALTER TABLE music_tracks ADD COLUMN IF NOT EXISTS analysis_attempted_at '
        'TIMESTAMP WITH TIME ZONE;' in _render('upgrade')
    )
    assert 'ALTER TABLE music_tracks DROP COLUMN analysis_attempted_at;' in _render('downgrade')


def test_the_model_holds_the_column() -> None:
    assert Base.metadata.tables['music_tracks'].c.analysis_attempted_at.nullable
