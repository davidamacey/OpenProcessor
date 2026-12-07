"""Revision 0041_motion_clips rendered to SQL with no database, against the hand-written plan.

The expectations are in ``tests/db/_motion_plan.py``, never read from the models or the migration. What only a
server can answer (that the SQL runs on a fresh and on an installed database, that the rows survive the re-key)
is in ``tests/db/test_motion_clips_upgrade.py`` and the whole-schema comparisons.
"""

from __future__ import annotations

import importlib
import io
import re
from functools import cache

import _motion_plan as plan  # tests/db is put on the path by tests/storage/conftest.py
from _schema_head import HEAD
from _storage_render import create_table_columns, create_tables
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.base import Base
from src.db.migrations.schema_0041 import tables
from src.db.models.library import VIDEO_ROTATIONS, VIDEO_TRANSFERS
from src.db.schema_check import code_head
from src.services.erasure import catalogue


MODULE = 'src.db.migrations.versions.0041_motion_clips'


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


def test_the_revision_follows_the_catch_up_and_is_the_head() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0041_motion_clips'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0040_installed_catchup'
    assert code_head() == HEAD


def test_it_creates_the_one_planned_table_with_its_policy() -> None:
    sql = upgrade_sql()
    assert re.findall(r'^CREATE TABLE (\w+)', sql, flags=re.M) == ['motion_clips']
    created = create_tables(sql)['motion_clips']
    assert create_table_columns(created) == list(plan.COLUMNS['motion_clips'])
    assert 'PRIMARY KEY (photo_key)' in created
    assert 'FOREIGN KEY (photo_key) REFERENCES photos(photo_key) ON DELETE CASCADE' in created
    assert 'tracks_reader text NOT NULL' in created
    assert 'size_bytes bigint NOT NULL' in created
    assert 'ALTER TABLE motion_clips FORCE ROW LEVEL SECURITY;' in sql
    for _table, policy in plan.POLICIES:
        assert f'CREATE POLICY {policy} ON motion_clips FOR ALL' in sql
    for check in plan.NAMED_CHECKS:
        assert f'CONSTRAINT {check} CHECK' in created


def test_the_frozen_lists_equal_the_models() -> None:
    assert tables.VIDEO_TRANSFERS_0041 == VIDEO_TRANSFERS
    assert tables.VIDEO_ROTATIONS_0041 == VIDEO_ROTATIONS


def test_the_copies_are_re_keyed_by_mapping_each_row_through_its_video() -> None:
    sql = upgrade_sql()
    steps = [
        'ALTER TABLE video_playables ADD COLUMN photo_key bigint;',
        (
            'UPDATE video_playables p SET photo_key = v.photo_key FROM library_videos v '
            'WHERE v.video_key = p.video_key;'
        ),
        'ALTER TABLE video_playables ALTER COLUMN photo_key SET NOT NULL;',
        (
            'CONSTRAINT fk_video_playables_photo_key_photos FOREIGN KEY (photo_key) REFERENCES '
            'photos(photo_key) ON DELETE CASCADE'
        ),
        (
            'ALTER TABLE video_playables ADD CONSTRAINT uq_video_playables_photo_mode '
            'UNIQUE (photo_key, mode);'
        ),
        'ALTER TABLE video_playables DROP COLUMN video_key;',
    ]
    positions = [sql.index(step) for step in steps]
    assert positions == sorted(positions)
    assert 'uq_video_playables_video_mode' not in sql


def test_the_upgrade_adds_the_two_foreign_key_indexes_and_deletes_nothing() -> None:
    sql = upgrade_sql()
    assert set(re.findall(r'^CREATE INDEX (\w+) ', sql, flags=re.M)) == plan.PLAIN_INDEXES
    assert not re.search(r'DELETE FROM|TRUNCATE|DROP (TABLE|INDEX)', sql)
    assert re.findall(r'DROP COLUMN (\w+)', sql) == ['video_key']


def test_the_downgrade_puts_the_video_key_back_after_dropping_the_table_and_the_live_copies() -> (
    None
):
    down = downgrade_sql()
    assert down.index('DROP TABLE motion_clips;') < down.index('DELETE FROM video_playables')
    assert down.index('DELETE FROM video_playables') < down.index(
        'ALTER TABLE video_playables DROP COLUMN photo_key;'
    )
    assert (
        'SET video_key = v.video_key FROM library_videos v WHERE v.photo_key = p.photo_key' in down
    )
    assert 'ALTER TABLE video_playables ALTER COLUMN video_key SET NOT NULL;' in down
    assert 'REFERENCES library_videos(video_key) ON DELETE CASCADE' in down
    assert (
        'ALTER TABLE video_playables ADD CONSTRAINT uq_video_playables_video_mode '
        'UNIQUE (project_id, video_key, mode);'
    ) in down
    assert 'CREATE INDEX ix_video_playables_video_key ON video_playables (video_key);' in down
    assert 'DROP INDEX ix_video_playables_project_id;' in down


def test_the_models_hold_the_planned_columns_of_the_clips_and_the_copies() -> None:
    clip = Base.metadata.tables['motion_clips']
    assert sorted(c.name for c in clip.columns) == sorted(plan.COLUMNS['motion_clips'])
    copies = [c.name for c in Base.metadata.tables['video_playables'].columns]
    # 0041 appends photo_key; 0056 appends attempts and facts_digest after it
    assert copies[-3:] == ['photo_key', 'attempts', 'facts_digest']
    assert 'video_key' not in copies


def test_a_motion_clip_row_holds_the_facts_of_a_video_row_by_the_stills_key() -> None:
    facts = {'size_bytes', 'duration_s', 'codec', 'width', 'height', 'container', 'codec_string',
             'audio_codec', 'bit_depth', 'transfer', 'frame_rate', 'rotation_deg'}  # fmt: skip
    clip = Base.metadata.tables['motion_clips']
    video = Base.metadata.tables['library_videos']
    for name in facts:
        assert str(clip.c[name].type) == str(video.c[name].type), name
        assert clip.c[name].nullable == video.c[name].nullable, name


def test_erasing_a_photo_reaches_the_clips_and_the_copies_through_the_photo_key() -> None:
    reach = {(e.table, e.column, e.reach, e.via) for e in catalogue.CATALOGUE}
    for table in ('motion_clips', 'video_playables'):
        assert (table, 'photo_key', 'cascade', 'photos') in reach, table
