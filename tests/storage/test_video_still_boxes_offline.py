"""Revision 0079_video_still_boxes with no database: the table, its policy and indexes, the three columns, the
downgrade and the models they must match.

The expectations are written in ``tests/db/_video_still_boxes_plan.py`` from the plan (``docs/design/v080_rust/
13_video_stage_choice_plan.md`` sections 4.10 and 4.13), never read from the revision. What needs a server (the SQL
running, the policy refusing, the models equal to the migrated schema, the plans of the reads) is
``tests/db/test_migrations.py`` and the whole-schema comparisons, pending the wave.
"""

from __future__ import annotations

import importlib
import io
import re
from functools import cache
from pathlib import Path

import _privacy_reads_plan as later  # revision 0082 appends to the table
import _video_still_boxes_plan as plan  # tests/db is put on the path by tests/storage/conftest.py
from _schema_head import HEAD
from _storage_render import create_table_columns, statements
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.base import Base
from src.db.models.items import Detection
from src.db.models.library_video import STILL_BOX_SOURCES, VideoFrame, VideoStillBox
from src.db.models.photos import PhotoProvenance
from src.db.schema_check import code_head


MODULE = 'src.db.migrations.versions.0079_video_still_boxes'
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


def test_the_revision_chains_on_0078_and_is_followed_by_the_head() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0079_video_still_boxes'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0078_pose_and_prompt_stages'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision in named
    # later revisions chain on it: the head of the code reaches 0079 through their down_revisions
    assert code_head() == HEAD != module.revision
    revision = code_head()
    while revision != module.revision:
        revision = importlib.import_module(f'src.db.migrations.versions.{revision}').down_revision


def _create() -> str:
    found = [s for s in statements(upgrade_sql()) if s.startswith('CREATE TABLE video_still_boxes')]
    assert len(found) == 1
    return found[0]


def test_the_table_has_the_columns_of_the_plan_in_order() -> None:
    assert tuple(create_table_columns(_create())) == plan.COLUMNS['video_still_boxes']


def test_the_keys_checks_and_foreign_keys_are_the_plans() -> None:
    sql = _create()
    assert 'still_box_key bigint GENERATED ALWAYS AS IDENTITY' in sql
    assert 'CONSTRAINT pk_video_still_boxes PRIMARY KEY (still_box_key)' in sql
    assert (
        'CONSTRAINT uq_video_still_boxes_frame_source UNIQUE (video_frame_key, source, ordinal)'
        in sql
    )
    for check in plan.NAMED_CHECKS:
        assert f'CONSTRAINT {check} CHECK' in sql
    assert "source IN ('object', 'pose', 'open_vocab')" in sql
    assert 'cardinality(box) = 4' in sql
    # the script renderer doubles a percent sign for the DBAPI
    assert re.search(r'cardinality\(keypoints\) %+ 3 = 0', sql)
    assert re.search(r'cardinality\(mask_polygon\) %+ 2 = 0', sql)
    for table, column, referenced, action in plan.FOREIGN_KEYS:
        found = re.search(
            rf'FOREIGN KEY \({column}\) REFERENCES {referenced}\(\w+\)( ON DELETE CASCADE)?', sql
        )
        assert found, (table, column)
        assert bool(found.group(1)) == (action == 'c'), (table, column)


def test_the_table_is_project_scoped_with_the_forced_policy() -> None:
    sql = upgrade_sql()
    assert 'ALTER TABLE video_still_boxes ENABLE ROW LEVEL SECURITY' in sql
    assert 'ALTER TABLE video_still_boxes FORCE ROW LEVEL SECURITY' in sql
    assert 'CREATE POLICY p_video_still_boxes_project ON video_still_boxes FOR ALL' in sql


def test_the_indexes_are_the_plans() -> None:
    sql = upgrade_sql()
    for name in plan.PLAIN_INDEXES:
        assert re.search(rf'CREATE INDEX IF NOT EXISTS {name} ON video_still_boxes', sql), name
    assert '(photo_key, video_frame_key)' in sql


def test_the_columns_are_nullable_and_added_last() -> None:
    sql = upgrade_sql()
    for table, column, kind in (
        ('video_frames', 'still_sha256', 'text'),
        ('detections', 'track_no', 'integer'),
        ('photo_provenance', 'origin_t_s', 'real'),
    ):
        assert f'ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} {kind} NULL' in sql
        assert f'ALTER TABLE {table} DROP COLUMN IF EXISTS {column}' in downgrade_sql()
    assert {t: tuple(c) for t, c in plan.ADDED_COLUMNS.items()} == {
        'video_frames': ('still_sha256',),
        'detections': ('track_no',),
        'photo_provenance': ('origin_t_s',),
    }


def test_the_downgrade_drops_the_columns_then_the_table() -> None:
    sql = downgrade_sql()
    assert sql.index('DROP COLUMN IF EXISTS origin_t_s') < sql.index(
        'DROP TABLE IF EXISTS video_still_boxes'
    )
    assert 'DROP TABLE IF EXISTS video_still_boxes' in sql


def test_the_models_match_the_plan() -> None:
    table = Base.metadata.tables[VideoStillBox.__tablename__]
    assert tuple(c.name for c in table.columns) == (
        *plan.COLUMNS['video_still_boxes'],
        *later.ADDED_COLUMNS['video_still_boxes'],
    )
    assert {i.name for i in table.indexes} == plan.PLAIN_INDEXES | {
        n for n in later.PARTIAL_INDEXES if n.startswith('ix_video_still_boxes_')
    }
    assert {
        c.name for c in table.constraints if c.name
    } >= plan.NAMED_CHECKS | plan.UNIQUE_CONSTRAINTS
    assert (*plan.SOURCES, 'region') == STILL_BOX_SOURCES  # revision 0082 adds the region source
    for model, added in (
        (VideoFrame, 'still_sha256'),
        (Detection, 'track_no'),
        (PhotoProvenance, 'origin_t_s'),
    ):
        columns = [c.name for c in Base.metadata.tables[model.__tablename__].columns]
        assert added in columns
