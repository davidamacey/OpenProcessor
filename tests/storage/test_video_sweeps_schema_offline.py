"""Revision 0042_video_sweeps rendered to SQL with no database, against the plan of lane c14-sweeps.

The expectation is written here from the card, never read from the migration. That the index builds and serves the
refresh sweep needs a server: ``tests/db/test_video_plans.py`` V38 (pending the wave).
"""

from __future__ import annotations

import importlib
import io
import re

from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.base import Base


MODULE = 'src.db.migrations.versions.0042_video_sweeps'
SPEECH = (
    'CREATE INDEX CONCURRENTLY ix_video_captions_speech ON video_captions (project_id, caption_key) '
    "WHERE source = 'speech'"
)


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return buffer.getvalue()


def test_the_revision_follows_the_motion_clips_revision() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0042_video_sweeps'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0041_motion_clips'


def test_the_upgrade_builds_the_one_partial_index_concurrently() -> None:
    sql = _render('upgrade')
    assert re.findall(r'CREATE [^;]*;', sql) == [SPEECH + ';']
    assert 'ALTER TABLE' not in sql
    assert 'CREATE TABLE' not in sql


def test_the_downgrade_drops_it_concurrently() -> None:
    sql = _render('downgrade')
    assert re.findall(r'DROP INDEX CONCURRENTLY IF EXISTS (\w+);', sql) == [
        'ix_video_captions_speech'
    ]
    assert 'CREATE' not in sql


def test_the_model_carries_the_same_partial_index() -> None:
    index = next(
        i
        for i in Base.metadata.tables['video_captions'].indexes
        if i.name == 'ix_video_captions_speech'
    )
    assert [c.name for c in index.columns] == ['project_id', 'caption_key']
    assert str(index.dialect_options['postgresql']['where']) == "source = 'speech'"
