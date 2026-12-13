"""Revision 0080_video_track_vectors with no database: the track key and its unique index, the wider target list,
the downgrade, the models they must match, and the vocabularies that list the video-frame target also listing the
video-track one.

The expectations are in ``tests/db/_video_track_vectors_plan.py`` from plan 14 section 4.8
(``docs/design/v080_rust/14_tracker_reid_plan.md``), never read from the revision. What needs a server (the SQL
running, the models equal to the migrated schema, the plans of the reads) is ``tests/db/test_migrations.py``, the
whole-schema comparisons and ``tests/db/test_video_track_vector_plans.py``, pending the wave.
"""

from __future__ import annotations

import importlib
import io
import re
from functools import cache
from pathlib import Path

import _privacy_reads_plan as later  # revision 0082 appends to the table after 0080
import _video_track_vectors_plan as plan  # tests/db is put on the path by tests/storage/conftest.py
from _schema_head import HEAD
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.base import Base
from src.db.models.embeddings import SPACE_TARGETS
from src.db.models.library_video import VideoObjectTrack
from src.db.schema_check import code_head


MODULE = 'src.db.migrations.versions.0080_video_track_vectors'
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


def test_the_revision_chains_on_0079_and_is_followed_by_the_head() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0080_video_track_vectors'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0079_video_still_boxes'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision in named
    # 0081 chains on it: the head of the code reaches 0080 through the later down_revisions
    assert code_head() == HEAD != module.revision
    revision = code_head()
    while revision != module.revision:
        revision = importlib.import_module(f'src.db.migrations.versions.{revision}').down_revision


def test_the_track_key_is_an_identity_column_with_a_unique_index() -> None:
    sql = upgrade_sql()
    assert (
        'ALTER TABLE video_object_tracks ADD COLUMN IF NOT EXISTS track_key bigint '
        'GENERATED ALWAYS AS IDENTITY' in sql
    )
    for name in plan.PLAIN_INDEXES:
        assert f'CREATE UNIQUE INDEX IF NOT EXISTS {name} ON video_object_tracks (track_key)' in sql


def test_the_target_list_gains_the_video_track_target_and_is_validated() -> None:
    sql = upgrade_sql()
    found = re.findall(
        r'ALTER TABLE embedding_spaces ADD CONSTRAINT ck_embedding_spaces_target CHECK '
        r'\(target IN \(([^)]*)\)\) NOT VALID',
        sql,
    )
    assert len(found) == 1
    assert tuple(re.findall(r"'([^']*)'", found[0])) == plan.SPACE_TARGETS
    assert 'ALTER TABLE embedding_spaces VALIDATE CONSTRAINT ck_embedding_spaces_target' in sql
    assert sql.index('DROP CONSTRAINT ck_embedding_spaces_target') < sql.index('ADD CONSTRAINT')


def test_the_lock_wait_is_bounded() -> None:
    assert "SET LOCAL lock_timeout = '60s'" in upgrade_sql()
    assert "SET LOCAL lock_timeout = '60s'" in downgrade_sql()


def test_the_downgrade_puts_the_old_list_back_not_valid_and_drops_the_key() -> None:
    sql = downgrade_sql()
    found = re.findall(
        r'ADD CONSTRAINT ck_embedding_spaces_target CHECK \(target IN \(([^)]*)\)\) NOT VALID', sql
    )
    assert len(found) == 1
    assert tuple(re.findall(r"'([^']*)'", found[0])) == plan.SPACE_TARGETS[:-1]
    assert 'VALIDATE CONSTRAINT' not in sql  # a video_track space keeps its row
    assert 'DROP INDEX IF EXISTS uq_video_object_tracks_key' in sql
    assert 'ALTER TABLE video_object_tracks DROP COLUMN IF EXISTS track_key' in sql


def test_the_models_match_the_plan() -> None:
    table = Base.metadata.tables[VideoObjectTrack.__tablename__]
    names = [c.name for c in table.columns]
    added = list(plan.ADDED_COLUMNS['video_object_tracks'])
    appended = list(later.ADDED_COLUMNS['video_object_tracks'])
    assert names[len(names) - len(appended) - len(added) :] == [*added, *appended]
    assert table.columns['track_key'].identity is not None
    assert table.columns['track_key'].identity.always
    assert {i.name for i in table.indexes} >= plan.PLAIN_INDEXES
    assert next(i for i in table.indexes if i.name == 'uq_video_object_tracks_key').unique
    assert SPACE_TARGETS == plan.SPACE_TARGETS
