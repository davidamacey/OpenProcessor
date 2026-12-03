"""Revision 0037_library_video rendered to SQL with no database, against the hand-written plan.

The expectations are in ``tests/db/_video_plan.py`` (written from INTERFACE section 4 of chapter 14 and its
rescope note), never read from the models or the migration. What only a server can answer (that the SQL runs,
that the policies refuse, that the models equal the database, the plans of V1 to V12 and V18 to V20) is in
``tests/db/test_video_plans.py``, ``test_migrations.py`` and the whole-schema comparisons.
"""

from __future__ import annotations

import importlib
import io
import logging
import re
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import _video_plan as plan  # tests/db is put on the path by tests/storage/conftest.py
import pytest
from _storage_render import create_table_columns, create_tables
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory
from pydantic import ValidationError

from scripts.db import migrate
from src.config.queue import QUEUE_PROFILE, TaskQueues
from src.db.base import Base
from src.db.migrations.schema_0037 import apply, changes
from src.db.schema_check import code_head
from src.db.vector_ddl import SIZED_TARGETS, TARGET_CODES
from src.domain import queue_words
from src.domain.claim_kinds import KINDS, ClaimKind, Layer, SubjectKind
from src.domain.claim_payloads import PAYLOAD_MODELS, VideoTrimSet, parse_payload, payload_json
from src.domain.embedding_spaces import Target
from src.services.erasure import catalogue
from src.tasks.queue_liveness import LIVENESS_QUEUES


MODULE = 'src.db.migrations.versions.0037_library_video'
VERSIONS = Path('src/db/migrations/versions')
BASE_HEAD = '0036_accounts'


def _render(module_name: str, name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(module_name), name)()
    return buffer.getvalue()


@cache
def upgrade_sql() -> str:
    return _render(MODULE, 'upgrade')


@cache
def downgrade_sql() -> str:
    return _render(MODULE, 'downgrade')


def test_the_revision_chains_on_the_head_it_was_written_against_and_is_the_one_head() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0037_library_video'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision in named
    # chapter 13's 0036 is not in this line yet: the join re-chains the revision after it
    assert module.down_revision == BASE_HEAD
    assert code_head() == '0040_installed_catchup', (
        'chapter 16 chains 0039 after the cut-over, then the 0040 catch-up'
    )
    assert ScriptDirectory.from_config(migrate.alembic_config()).get_heads() == [code_head()]


def test_every_planned_table_is_created_once_in_dependency_order_with_its_columns() -> None:
    created = create_tables(upgrade_sql())
    assert list(created) == list(plan.CREATION_ORDER)
    assert set(plan.CREATION_ORDER) == plan.TABLES
    for table, columns in plan.COLUMNS.items():
        assert create_table_columns(created[table]) == list(columns), table


def test_the_models_have_the_planned_tables_and_columns() -> None:
    for table, columns in plan.COLUMNS.items():
        assert [c.name for c in Base.metadata.tables[table].columns] == list(columns), table
    for table, added in plan.ADDED_COLUMNS.items():
        names = [c.name for c in Base.metadata.tables[table].columns]
        assert set(added) <= set(names), table


def test_the_existing_tables_gain_exactly_the_planned_columns_with_constant_defaults() -> None:
    sql = upgrade_sql()
    added: dict[str, list[str]] = {}
    for table, body in re.findall(r'^ALTER TABLE (\w+) (ADD COLUMN [^;]*);', sql, flags=re.M):
        added.setdefault(table, []).extend(re.findall(r'ADD COLUMN (\w+) ', body))
        added[table].extend(re.findall(r', ADD COLUMN (\w+) ', body))
    assert {t: tuple(dict.fromkeys(c)) for t, c in added.items()} == plan.ADDED_COLUMNS
    defaults = [
        d
        for body in re.findall(r'ADD COLUMN [^;]*;', sql)
        for d in re.findall(r'DEFAULT ([^,;]*)', body)
    ]
    assert defaults == ["'photo'", "'photo'"]


def test_the_revision_only_adds() -> None:
    """The columns, index, check and claims column the chapter removes are ``0037b``'s: this revision drops no
    table or index, deletes only the ``library_videos`` rows, drops constraints only to swap a list, and drops one
    column: ``video_playables.video_key``, replaced by ``photo_key`` (D-F2-1, an unreleased revision edited)."""
    sql = upgrade_sql()
    rekey = 'ALTER TABLE video_playables DROP COLUMN video_key;'
    assert sql.count(rekey) == 1
    assert not re.search(
        r'DROP (TABLE|COLUMN|INDEX)|ALTER COLUMN|RENAME|TRUNCATE', sql.replace(rekey, '')
    )
    assert re.findall(r'^DELETE FROM (\w+)', sql, flags=re.M) == ['library_videos']
    swapped = {name for _t, name in plan.CLOSED_LISTS}
    assert set(re.findall(r'DROP CONSTRAINT (\w+)', sql)) == swapped


def test_the_prepared_copies_are_keyed_by_photo_on_the_emptied_table_and_the_downgrade_restores_the_video_key() -> (
    None
):
    sql = upgrade_sql()
    delete = sql.index('DELETE FROM library_videos')
    drop = sql.index('ALTER TABLE video_playables DROP COLUMN video_key;')
    add = sql.index('ALTER TABLE video_playables ADD COLUMN photo_key bigint NOT NULL')
    assert delete < drop < add < sql.index('CREATE TABLE video_frames')
    assert (
        'CONSTRAINT fk_video_playables_photo_key_photos REFERENCES photos(photo_key) ON DELETE CASCADE'
        in sql
    )
    assert (
        'ALTER TABLE video_playables ADD CONSTRAINT uq_video_playables_photo_mode '
        'UNIQUE (photo_key, mode);'
    ) in sql
    assert 'uq_video_playables_video_mode' not in sql
    down = downgrade_sql()
    assert down.index('DELETE FROM video_playables;') < down.index(
        'ALTER TABLE video_playables DROP COLUMN photo_key;'
    )
    assert 'REFERENCES library_videos(video_key) ON DELETE CASCADE' in down
    assert (
        'ALTER TABLE video_playables ADD CONSTRAINT uq_video_playables_video_mode '
        'UNIQUE (project_id, video_key, mode);'
    ) in down
    assert 'CREATE INDEX ix_video_playables_video_key ON video_playables (video_key);' in down
    assert [c.name for c in Base.metadata.tables['video_playables'].columns][-1] == 'photo_key'


def test_a_motion_clip_row_holds_the_facts_of_a_video_row_by_the_stills_key() -> None:
    created = create_tables(upgrade_sql())['motion_clips']
    assert 'PRIMARY KEY (photo_key)' in created
    assert 'FOREIGN KEY (photo_key) REFERENCES photos(photo_key) ON DELETE CASCADE' in created
    assert 'tracks_reader text NOT NULL' in created
    assert 'size_bytes bigint NOT NULL' in created
    facts = {'size_bytes', 'duration_s', 'codec', 'width', 'height', 'container', 'codec_string',
             'audio_codec', 'bit_depth', 'transfer', 'frame_rate', 'rotation_deg'}  # fmt: skip
    clip = Base.metadata.tables['motion_clips']
    video = Base.metadata.tables['library_videos']
    for name in facts:
        assert str(clip.c[name].type) == str(video.c[name].type), name
        assert clip.c[name].nullable == video.c[name].nullable, name
    assert {'ck_motion_clips_transfer', 'ck_motion_clips_rotation_deg'} <= plan.NAMED_CHECKS


def test_the_data_step_comes_first_and_the_preflight_refuses_a_claim_with_a_video_subject() -> None:
    sql = upgrade_sql()
    preflight = sql.index('subject_video_key IS NOT NULL')
    assert 'claims name a video' in sql[preflight : preflight + 600]
    assert "ERRCODE = 'check_violation'" in sql[preflight : preflight + 600]
    assert (
        preflight
        < sql.index('DELETE FROM library_videos')
        < sql.index('ALTER TABLE photos ADD COLUMN')
    )
    # the new NOT NULL column goes onto an emptied table
    assert sql.index('DELETE FROM library_videos') < sql.index(
        'ALTER TABLE library_videos ADD COLUMN photo_key bigint NOT NULL'
    )
    assert not re.search(r'DELETE FROM claims', sql)


class _Connection:
    def __init__(self) -> None:
        self.statements: list[str] = []

    def execute(self, statement: Any) -> Any:
        self.statements.append(str(statement))
        return SimpleNamespace(one=lambda: (7, 2))


def test_the_data_step_logs_the_rows_and_those_in_the_trash_before_it_deletes(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    connection = _Connection()
    executed: list[str] = []
    fake_op = SimpleNamespace(
        execute=lambda sql: executed.append(sql),
        get_context=lambda: SimpleNamespace(as_sql=False),
        get_bind=lambda: connection,
    )
    monkeypatch.setattr(apply, 'op', fake_op)
    with caplog.at_level(logging.WARNING, logger='alembic.runtime.migration'):
        apply._data_step()
    assert connection.statements == [changes.COUNT_VIDEOS]
    assert '7 library_videos rows (2 of them in the trash)' in caplog.text
    assert executed == [changes.PREFLIGHT, changes.DELETE_VIDEOS]


@pytest.mark.parametrize('table', sorted(plan.TABLES - plan.UNPROTECTED))
def test_each_new_project_table_is_closed_by_forced_row_level_security(table: str) -> None:
    sql = upgrade_sql()
    assert 'project_id' in plan.COLUMNS[table]
    assert f'ALTER TABLE {table} ENABLE ROW LEVEL SECURITY' in sql
    assert f'ALTER TABLE {table} FORCE ROW LEVEL SECURITY' in sql
    expected = '(SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())'
    policy = re.search(
        rf'CREATE POLICY p_{table}_project ON {table} FOR ALL USING \((.*?)\) WITH CHECK \((.*?)\);',
        sql,
    )
    assert policy
    assert policy.group(1) == policy.group(2) == expected
    assert (table, f'p_{table}_project') in plan.POLICIES


def _check_list(sql: str, table: str, name: str) -> tuple[str, ...]:
    found = re.findall(
        rf'ALTER TABLE {table} ADD CONSTRAINT {name} CHECK \(\w+ IN \(([^)]*)\)\)', sql
    )
    assert len(found) == 1, (table, name)
    return tuple(re.findall(r"'([^']*)'", found[0]))


@pytest.mark.parametrize(('table', 'name'), sorted(plan.CLOSED_LISTS))
def test_each_widened_closed_list_is_the_plans_and_the_models(table: str, name: str) -> None:
    from src.db.models.analysis import ANALYSER_KINDS
    from src.db.models.embeddings import SPACE_TARGETS
    from src.db.models.gallery import FILE_ROLES
    from src.db.models.library import PLAYABLE_MODES

    models = {
        'analysers': ANALYSER_KINDS,
        'embedding_spaces': SPACE_TARGETS,
        'video_playables': PLAYABLE_MODES,
        'photo_files': FILE_ROLES,
        'orphan_files': FILE_ROLES,
        'queue_controls': TaskQueues.ALL,
    }
    expected = plan.CLOSED_LISTS[table, name]
    assert _check_list(upgrade_sql(), table, name) == expected
    assert models[table] == expected
    assert name in plan.NAMED_CHECKS


@pytest.mark.parametrize(('table', 'name'), sorted(plan.COLUMN_CHECKS))
def test_each_check_beside_a_new_column_is_the_plans(table: str, name: str) -> None:
    from src.db.models.photos import MEDIA_KINDS

    expected = plan.COLUMN_CHECKS[table, name]
    assert _check_list(upgrade_sql(), table, name) == expected
    assert expected == MEDIA_KINDS
    assert name in plan.NAMED_CHECKS


@pytest.mark.parametrize(('table', 'name'), sorted(plan.TABLE_CHECKS))
def test_each_check_inside_a_new_table_is_the_plans(table: str, name: str) -> None:
    from src.db.models.library_video import CAPTION_SOURCES

    expected = plan.TABLE_CHECKS[table, name]
    found = re.search(
        rf'CONSTRAINT {name} CHECK \(([^\n]*?)\),?\n', create_tables(upgrade_sql())[table]
    )
    assert found
    assert tuple(re.findall(r"'([^']*)'", found.group(1))) == expected
    assert expected == CAPTION_SOURCES
    assert name in plan.NAMED_CHECKS


def test_a_media_kind_outside_the_list_is_refused_by_the_ddl_text() -> None:
    sql = upgrade_sql()
    assert "CHECK (media_kind IN ('photo', 'video'))" in sql
    assert "media_kind text NOT NULL DEFAULT 'photo'" in sql
    assert "'audio'" not in sql
    assert 'ALTER TABLE photos ADD CONSTRAINT ck_photos_media_kind' in sql
    assert 'ALTER TABLE photo_state ADD CONSTRAINT ck_photo_state_media_kind' in sql


def test_the_boxes_of_an_object_track_hold_four_numbers_and_a_track_number_needs_a_frame() -> None:
    created = create_tables(upgrade_sql())['video_object_tracks']
    for (table, name), body in plan.BOX_CHECKS.items():
        assert table == 'video_object_tracks'
        assert f'CONSTRAINT {name} CHECK ({body})' in created
    sql = upgrade_sql()
    assert (
        (
            'ALTER TABLE faces ADD CONSTRAINT ck_faces_track_needs_frame '
            'CHECK (track_no IS NULL OR video_frame_key IS NOT NULL);'
        )
        in sql
    )  # the first draft's equality check would refuse every row stored before the tracks exist
    assert 'best_box real[] NOT NULL' in created
    assert 'crop_key' not in sql


def test_the_queue_list_is_frozen_and_equals_the_queues_the_build_declares() -> None:
    assert changes.QUEUE_NAMES_0037 == TaskQueues.ALL
    assert (
        plan.CLOSED_LISTS['queue_controls', 'ck_queue_controls_queue'] == changes.QUEUE_NAMES_0037
    )


def test_the_primary_keys_and_the_unique_keys_are_the_interfaces() -> None:
    created = create_tables(upgrade_sql())
    assert 'PRIMARY KEY (video_frame_key)' in created['video_frames']
    assert 'CONSTRAINT uq_video_frames_time UNIQUE (photo_key, t_s)' in created['video_frames']
    assert 'PRIMARY KEY (photo_key, track_no)' in created['video_object_tracks']
    assert 'PRIMARY KEY (photo_key, track_no)' in created['video_face_tracks']
    assert 'PRIMARY KEY (caption_key)' in created['video_captions']
    assert 'PRIMARY KEY (caption_key, seq)' in created['video_caption_text']
    assert 'PRIMARY KEY (photo_key)' in created['video_highlights']
    assert (
        'ALTER TABLE library_videos ADD CONSTRAINT uq_library_videos_photo UNIQUE (photo_key);'
        in upgrade_sql()
    )
    text_fold = re.search(
        r'text_fold tsvector GENERATED ALWAYS AS \((.*?)\) STORED', created['video_caption_text']
    )
    assert text_fold
    assert text_fold.group(1) == "to_tsvector('public.op_simple', text)"


def test_the_indexes_are_exactly_the_planned_ones_and_partial_where_planned() -> None:
    sql = upgrade_sql()
    statements = re.findall(r'^CREATE (?:UNIQUE )?INDEX (\w+) ON [^;]*;', sql, flags=re.M)
    assert sorted(statements) == sorted(plan.PARTIAL_INDEXES | plan.PLAIN_INDEXES)
    for match in re.finditer(r'^CREATE (?:UNIQUE )?INDEX (\w+) ON ([^;]*);', sql, flags=re.M):
        assert (' WHERE ' in match.group(2)) == (match.group(1) in plan.PARTIAL_INDEXES), (
            match.group(1)
        )
    assert 'CONCURRENTLY' not in sql


def test_the_key_statements_are_written_as_the_interface_gives_them() -> None:
    sql = upgrade_sql()
    for statement in (
        (
            'CREATE INDEX ix_photo_state_videos ON photo_state '
            "(project_id, taken_local DESC NULLS LAST, photo_key DESC) WHERE media_kind = 'video';"
        ),
        (
            'CREATE INDEX ix_faces_video_track ON faces (photo_key, track_no) '
            'WHERE track_no IS NOT NULL;'
        ),
        'CREATE INDEX ix_video_face_tracks_exemplar ON video_face_tracks (exemplar_face_key);',
        (
            'CREATE UNIQUE INDEX uq_video_captions_track ON video_captions '
            '(photo_key, source, language) NULLS NOT DISTINCT;'
        ),
        (
            'CREATE INDEX ix_video_highlights_score ON video_highlights '
            '(project_id, score DESC, photo_key DESC);'
        ),
        (
            'CREATE INDEX ix_video_object_tracks_class ON video_object_tracks '
            '(project_id, class_name, photo_key DESC);'
        ),
        (
            'CREATE INDEX ix_text_lines_video_frame_key ON text_lines (video_frame_key) '
            'WHERE video_frame_key IS NOT NULL;'
        ),
    ):
        assert statement in sql, statement


def test_no_index_is_built_before_the_columns_and_tables_it_names_exist() -> None:
    sql = upgrade_sql()
    first_index = min(m.start() for m in re.finditer(r'^CREATE (?:UNIQUE )?INDEX', sql, flags=re.M))
    for column_statement in (
        'ALTER TABLE faces ADD COLUMN video_frame_key',
        'ALTER TABLE text_lines ADD COLUMN video_frame_key',
        'CREATE TABLE video_highlights',
        'ALTER TABLE photo_state ADD COLUMN media_kind',
    ):
        assert sql.index(column_statement) < first_index, column_statement


def test_the_foreign_keys_cascade_with_their_photo_frame_or_caption_as_planned() -> None:
    sql = upgrade_sql()
    created = create_tables(sql)
    for table, column, ref, action in sorted(plan.FOREIGN_KEYS):
        assert action == 'c', (table, column)
        if column == 'project_id':
            continue
        if table in created:
            needle = f'FOREIGN KEY ({column}) REFERENCES {ref}('
            assert needle in created[table], (table, column)
            assert f'REFERENCES {ref}(' in created[table]
            continue
        # a column added to a table that exists carries its foreign key inline
        inline = re.search(
            rf'CONSTRAINT fk_{table}_{column}_{ref} REFERENCES {ref}\(\w+\) ON DELETE CASCADE', sql
        )
        assert inline, (table, column)
    for line in create_tables(sql).values():
        assert line.count('FOREIGN KEY') == line.count('ON DELETE CASCADE')
    # the frame a face or a text line stands on is created before the columns that point at it
    assert sql.index('CREATE TABLE video_frames') < sql.index('ALTER TABLE faces ADD COLUMN')


def test_the_upgrade_seeds_the_trim_claim_kind_and_the_downgrade_removes_it() -> None:
    sql = upgrade_sql()
    insert = sql[sql.index('INSERT INTO claim_kinds') :].split(';')[0]
    for kind in plan.CLAIM_KINDS:
        assert f"'{kind}', 'photo', 'photo', false, false" in insert
    row = re.search(r'DELETE FROM claim_kinds WHERE kind IN \(([^)]*)\);', downgrade_sql())
    assert row
    assert tuple(re.findall(r"'([^']*)'", row.group(1))) == plan.CLAIM_KINDS


def test_the_trim_claim_is_in_the_catalogue_with_a_payload_and_no_rank_effect() -> None:
    from src.domain.claim_kinds import RANK_EFFECT

    info = KINDS[ClaimKind.VIDEO_TRIM]
    assert (info.subject_kind, info.layer) == (SubjectKind.PHOTO, Layer.PHOTO)
    assert (info.pins_geometry, info.asserts_object) == (False, False)
    assert PAYLOAD_MODELS[ClaimKind.VIDEO_TRIM] is VideoTrimSet
    assert RANK_EFFECT[ClaimKind.VIDEO_TRIM] is False
    assert (ClaimKind.VIDEO_TRIM.value,) == changes.NEW_CLAIM_KINDS
    payload = VideoTrimSet(start_s=3.0, end_s=18.5)
    assert parse_payload(ClaimKind.VIDEO_TRIM, payload_json(payload)) == payload


@pytest.mark.parametrize(
    'bad', [{'start_s': 5, 'end_s': 5}, {'start_s': 6, 'end_s': 5}, {'start_s': -1, 'end_s': 5}]
)
def test_a_trim_that_does_not_end_after_it_starts_is_refused(bad: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        VideoTrimSet.model_validate(bad)


def test_the_downgrade_undoes_every_change_and_restores_the_old_lists_not_valid() -> None:
    sql = downgrade_sql()
    assert re.findall(r'^DROP TABLE (\w+);', sql, flags=re.M) == list(reversed(plan.CREATION_ORDER))
    dropped: dict[str, list[str]] = {}
    for table, body in re.findall(r'^ALTER TABLE (\w+) (DROP COLUMN [^;]*);', sql, flags=re.M):
        dropped[table] = re.findall(r'DROP COLUMN (\w+)', body)
    assert {t: tuple(c) for t, c in dropped.items()} == dict(plan.ADDED_COLUMNS)
    assert 'DROP INDEX ix_photo_state_videos;' in sql
    for (table, name), old in plan.PREVIOUS_LISTS.items():
        restored = re.search(
            rf'ALTER TABLE {table} ADD CONSTRAINT {name} CHECK \(\w+ IN \(([^)]*)\)\) NOT VALID;',
            sql,
        )
        assert restored, (table, name)
        assert tuple(re.findall(r"'([^']*)'", restored.group(1))) == old
    assert 'DELETE FROM library_videos' not in sql  # the deleted rows are not restored


def test_the_frozen_lists_keep_the_older_revisions_rendering_what_they_always_did() -> None:
    nineteen = _render('src.db.migrations.versions.0019_library', 'upgrade')
    for table, name in (
        ('embedding_spaces', 'ck_embedding_spaces_target'),
        ('analysers', 'ck_analysers_kind'),
    ):
        listed = _check_list(nineteen, table, name)
        assert not {'video_frame', 'video_analysis'} & set(listed), name
    created = create_tables(nineteen)
    assert "'preview'" not in created['video_playables']
    assert "'subtitle'" not in created['orphan_files']
    thirty_one = _render('src.db.migrations.versions.0031_library_completeness', 'upgrade')
    assert 'video_analysis' not in _check_list(thirty_one, 'analysers', 'ck_analysers_kind')
    assert "'media_analyse'" not in thirty_one


def test_every_new_table_is_in_the_table_use_list_and_every_subject_key_in_the_erasure_catalogue() -> (
    None
):
    from src.db.table_use import TABLE_USE

    assert plan.TABLES - set(TABLE_USE) == set()
    assert all(len(TABLE_USE[t]) == 3 and all(TABLE_USE[t]) for t in plan.TABLES)
    reach = {(e.table, e.column, e.reach, e.via) for e in catalogue.CATALOGUE}
    for table in (
        'video_frames',
        'video_object_tracks',
        'video_face_tracks',
        'video_captions',
        'video_highlights',
        'library_videos',
        'motion_clips',
        'video_playables',
    ):
        assert (table, 'photo_key', 'cascade', 'photos') in reach, table
    assert ('video_caption_text', 'caption_key', 'cascade', 'video_captions') in reach
    assert ('faces', 'video_frame_key', 'cascade', 'video_frames') in reach
    assert ('text_lines', 'video_frame_key', 'cascade', 'video_frames') in reach
    assert ('video_face_tracks', 'exemplar_face_key', 'cascade', 'faces') in reach


def test_the_video_frame_target_is_sized_and_has_its_code_and_its_space() -> None:
    from src.db.models.embeddings import SPACE_TARGETS

    assert Target.VIDEO_FRAME.value == 'video_frame' in SPACE_TARGETS
    assert TARGET_CODES[Target.VIDEO_FRAME] == 'v'
    assert len(set(TARGET_CODES.values())) == len(Target)
    assert Target.VIDEO_FRAME in SIZED_TARGETS


def _versions() -> tuple[Any, Any]:
    def version(key: str) -> Any:
        return SimpleNamespace(
            id=key, model_key=key, version=1, native_dim=1024, modalities=['image']
        )

    return version('frame_enc'), version('crop_enc')


def test_a_library_gets_a_video_frame_space_made_by_the_frame_encoder() -> None:
    import uuid

    from src.services.embedding_spaces import spaces

    frame, crop = _versions()
    face: Any = SimpleNamespace(id='face', model_key='face_enc', version=1, native_dim=512)
    project = uuid.uuid4()
    with_video = spaces.default_space_rows(
        project, frame=frame, crop=crop, created_by='t', face=face, video_frames=True
    )
    by_target = {row.target: row for row in with_video}
    assert set(by_target) == {*spaces.DEFAULT_TARGETS, Target.FACE, Target.VIDEO_FRAME}
    assert (
        by_target[Target.VIDEO_FRAME].model_version_id == by_target[Target.FRAME].model_version_id
    )
    assert by_target[Target.VIDEO_FRAME].space_key == by_target[Target.FRAME].space_key
    assert all(r.role.value == 'primary' and r.status.value == 'ready' for r in with_video)
    plain = spaces.default_space_rows(project, frame=frame, crop=crop, created_by='t')
    assert Target.VIDEO_FRAME not in {row.target for row in plain}  # a workspace has no videos


def test_core_follows_the_frame_encoder_for_its_video_frame_space() -> None:
    from src.services import core_library

    assert core_library._TARGET_USE[Target.VIDEO_FRAME] == core_library._TARGET_USE[Target.FRAME]


def test_the_encoder_of_a_video_frame_space_is_the_frame_encoder_for_a_library_and_a_workspace() -> (
    None
):
    from src.clients.pe_encoder import served_encoder_for
    from src.services.embedding_spaces.encoder_guard import served_build_for

    assert served_encoder_for(Target.VIDEO_FRAME) == served_encoder_for(Target.FRAME)
    assert served_encoder_for(Target.VIDEO_FRAME) != served_encoder_for(Target.ITEM)
    assert served_build_for(Target.VIDEO_FRAME, library=True) == served_build_for(
        Target.FRAME, library=True
    )


def test_a_video_frame_space_is_not_registered_by_hand() -> None:
    import asyncio
    import uuid

    from src.domain.embedding_spaces import EmbeddingSpaceError
    from src.services.embedding_spaces import spaces

    with pytest.raises(EmbeddingSpaceError) as caught:
        asyncio.run(
            spaces.register_space(
                None,  # type: ignore[arg-type]  # refused before the session is touched
                uuid.uuid4(),
                model_key='x',
                version=1,
                target=Target.VIDEO_FRAME,
                created_by='t',
            )
        )
    assert caught.value.code == 'embedding_space_target_fixed'


def test_the_vector_search_reads_a_video_frame_space_by_its_frame_key() -> None:
    from src.db.repos import vector_search

    source, subject = vector_search._from(Target.VIDEO_FRAME)
    assert source.startswith('video_frames s JOIN photo_state ps ON ps.photo_key = s.photo_key')
    assert 'ps.trashed_at IS NULL' in source
    assert subject == 's.video_frame_key'
    assert vector_search._columns(Target.VIDEO_FRAME).startswith('s.video_frame_key AS item_key')
    for other in (Target.ITEM_TEXT,):
        with pytest.raises(ValueError, match='video-frame'):
            vector_search._from(other)


def test_the_new_queue_is_in_every_list_that_names_the_queues() -> None:
    assert TaskQueues.MEDIA_ANALYSE == 'media_analyse'
    assert TaskQueues.MEDIA_ANALYSE in TaskQueues.ALL
    assert QUEUE_PROFILE[TaskQueues.MEDIA_ANALYSE] == 'core'
    assert TaskQueues.MEDIA_ANALYSE in queue_words.PAUSABLE_QUEUES
    assert queue_words.QUEUE_LABELS[TaskQueues.MEDIA_ANALYSE]
    assert TaskQueues.MEDIA_ANALYSE in LIVENESS_QUEUES
    assert set(queue_words.QUEUE_LABELS) == set(queue_words.PAUSABLE_QUEUES)


def test_the_prepare_ahead_tick_has_its_own_advisory_lock_number() -> None:
    from src.config import advisory_locks

    assert advisory_locks.LIBRARY_VIDEO_PREPARE == 97
    numbers = [v for k, v in vars(advisory_locks).items() if k.isupper() and isinstance(v, int)]
    assert numbers.count(97) == 1
    assert len(numbers) == len(set(numbers)), 'two lock classes share a number'


def test_the_video_frame_vector_table_is_made_like_a_frame_table_with_its_own_code() -> None:
    """V12's offline half: no index and no statement of its own; the name carries the code ``v``."""
    from src.db import vector_ddl

    frame = vector_ddl.create_statements(12, 'frame', 'enc_a', 1024, app_role='op_app')
    video = vector_ddl.create_statements(12, 'video_frame', 'enc_a', 1024, app_role='op_app')
    assert vector_ddl.qualified(12, 'video_frame', 'enc_a') == 'vec.v12_v_enc_a'
    assert [s.replace('v12_v_enc_a', 'T') for s in video] == [
        s.replace('v12_f_enc_a', 'T') for s in frame
    ]
    assert vector_ddl.size_statements(12, 'video_frame', 'enc_a')  # the stats count its rows


def test_the_exact_search_statement_is_one_text_the_search_and_the_plan_test_share() -> None:
    from src.db.repos import vector_search

    sql = vector_search.exact_sql(
        Target.VIDEO_FRAME, 'vec.v12_v_enc_a', 's.photo_key = :video', None
    )
    assert 'FROM video_frames s JOIN photo_state ps' in sql
    assert 'JOIN vec.v12_v_enc_a v ON v.subject_key = s.video_frame_key' in sql
    assert 's.photo_key = :video' in sql


# --- 0037b_library_video_cutover (lane L-VI1b): what nothing reads any more is dropped ------------

CUTOVER = 'src.db.migrations.versions.0037b_library_video_cutover'


@cache
def cutover_up() -> str:
    return _render(CUTOVER, 'upgrade')


@cache
def cutover_down() -> str:
    return _render(CUTOVER, 'downgrade')


def test_the_cutover_chains_after_0037_and_is_the_only_head() -> None:
    module = importlib.import_module(CUTOVER)
    assert module.down_revision == '0037_library_video'
    assert len(module.revision) <= 32
    assert (
        code_head() == '0040_installed_catchup'
    )  # chapter 16 chains 0039 after it, then the 0040 catch-up


def test_the_cutover_drops_the_two_columns_the_index_and_the_claims_column() -> None:
    sql = cutover_up()
    assert 'ALTER TABLE library_videos DROP COLUMN video_id, DROP COLUMN trashed_at;' in sql
    assert 'DROP CONSTRAINT uq_library_videos_video_id;' in sql
    assert 'DROP INDEX ix_library_videos_trashed;' in sql
    assert 'ALTER TABLE claims DROP COLUMN subject_video_key;' in sql
    assert not re.search(r'DROP TABLE|DELETE FROM|TRUNCATE', sql), 'the cut-over deletes no row'


def test_the_cutover_makes_both_indexes_and_the_check_again_without_the_dropped_columns() -> None:
    sql = cutover_up()
    assert (
        'CREATE INDEX ix_library_videos_size ON library_videos (project_id, size_bytes DESC);'
        in sql
    )
    created = re.search(
        r'CREATE UNIQUE INDEX uq_claims_op_subject ON claims \(([^)]*)\)([^;]*);', sql
    )
    assert created
    assert [c.strip() for c in created.group(1).split(',')] == [
        'op_id', 'kind', 'photo_key', 'subject_crop_id', 'subject_box_id', 'subject_face_id',
        'subject_pair_id', 'subject_entity_key',
    ]  # fmt: skip
    assert 'NULLS NOT DISTINCT' in created.group(2)
    assert "WHERE op_id IS NOT NULL AND kind <> 'withdraw'" in created.group(2)
    assert (
        "ADD CONSTRAINT ck_claims_media_subject CHECK (subject_kind <> 'media' OR photo_key IS NOT NULL);"
        in sql
    )
    # the index is dropped by name before the column goes and made again after it
    assert (
        sql.index('DROP INDEX uq_claims_op_subject;')
        < sql.index('DROP COLUMN subject_video_key')
        < sql.index('CREATE UNIQUE INDEX uq_claims_op_subject')
    )
    assert 'subject_video_key' not in sql[sql.index('CREATE UNIQUE INDEX uq_claims_op_subject') :]


def test_the_cutover_refuses_while_a_claim_names_a_video_before_it_drops_anything() -> None:
    sql = cutover_up()
    preflight = sql.index('subject_video_key IS NOT NULL')
    assert "ERRCODE = 'check_violation'" in sql[preflight : preflight + 600]
    assert preflight < sql.index('DROP CONSTRAINT ck_claims_media_subject')


def test_the_cutover_downgrade_adds_the_columns_back_and_restores_the_old_indexes(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger='alembic.runtime.migration'):
        sql = cutover_down()
    assert 'video_id uuid NOT NULL DEFAULT uuidv7()' in sql
    assert 'ADD COLUMN trashed_at timestamptz NULL' in sql
    assert 'ADD COLUMN subject_video_key bigint NULL' in sql
    assert 'WHERE trashed_at IS NULL' in sql
    assert 'untrashed' in caplog.text


def test_the_moment_search_reads_its_two_word_indexes_through_pinned_revoked_definer_functions() -> (
    None
):
    """``@@`` is not leakproof under row-level security, so each GIN index is read by a definer key function."""
    up, down = upgrade_sql(), downgrade_sql()
    for name in ('op_video_cues_matching', 'op_video_frames_matching'):
        created = re.search(
            rf'CREATE OR REPLACE FUNCTION public\.{name}\(.*?END \$f\$', up, flags=re.S
        )
        assert created, name
        assert 'SECURITY DEFINER' in created.group(0)
        assert 'SET search_path = pg_catalog, pg_temp' in created.group(0)
        assert 'public.op_bound_project_strict()' in created.group(0)
        assert f'public.{name}(tsquery, integer)' in up.split('REVOKE ALL ON FUNCTION')[1]
        assert f'public.{name}(tsquery, integer)' in down.split('DROP FUNCTION')[1]
    assert 'FROM PUBLIC' in up
    assert down.index('DROP FUNCTION') < down.index('DROP TABLE video_frames')
    for index in ('ix_video_caption_text_words', 'ix_text_lines_video_words'):
        assert up.index(f'CREATE INDEX {index} ') > up.index('CREATE TABLE video_caption_text')


def test_the_word_indexes_match_the_expressions_the_functions_and_the_models_use() -> None:
    sql = upgrade_sql()
    assert re.search(
        r'CREATE INDEX ix_text_lines_video_words ON text_lines USING gin \(project_id, '
        r"to_tsvector\('public\.op_simple', text\)\) WHERE video_frame_key IS NOT NULL;",
        sql,
    )
    assert (
        'CREATE INDEX ix_video_caption_text_words ON video_caption_text USING gin (project_id, text_fold);'
        in sql
    )
    assert {i.name for i in Base.metadata.tables['text_lines'].indexes} >= {
        'ix_text_lines_video_words'
    }
    assert {i.name for i in Base.metadata.tables['video_caption_text'].indexes} >= {
        'ix_video_caption_text_words'
    }
