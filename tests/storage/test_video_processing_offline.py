"""Revision 0077_video_processing with no database: the frozen lists, the statements and the models they must match.

The expectations are written here from the plan (``docs/design/v080_rust/13_video_stage_choice_plan.md`` sections
4.2, 4.12 and 4.13), never read from the revision. What needs a server (the columns and the index created, the stored
stages and the ledger reasons moved, the downgrade, the drift of the models against the migrated schema) is
``tests/db/test_video_processing_migration.py`` and ``tests/db/test_migrations.py``, pending the wave.
"""

from __future__ import annotations

import re

from sqlalchemy import DefaultClause

from src.db.base import Base
from src.db.migrations.schema_0077 import apply, changes
from src.db.models.analysis import AnalysisLedger
from src.db.models.config import PROJECT_STATE_KEYS, ProjectSettings
from src.db.models.library import LibraryVideo
from src.db.repos.settings import SETTINGS_COLUMNS
from src.domain.staged_analysis import STAGE_OFF_REASON
from src.services.library.video import analyse_ports


TABLES = {'project_settings', 'library_videos', 'analysis_ledger', 'photos', 'project_state'}
REOPEN = {
    'video_choice_invalid',
    'model_missing',
    'video_engine_lacks_tasks',
    'video_tasks_rejected',
    'would_drop_outputs',
}


def _statements() -> tuple[str, ...]:
    return (
        *changes.ADD_COLUMNS,
        *changes.DROP_COLUMNS,
        changes.CREATE_REOPEN_INDEX,
        changes.DROP_REOPEN_INDEX,
        changes.STAGES_BOUNDS,
        changes.STAGES_MOVE,
        changes.LEDGER_BOUNDS,
        changes.LEDGER_MOVE,
        *changes.WIDEN_STATE_KEYS,
        *changes.NARROW_STATE_KEYS,
    )


def test_the_reopenable_reasons_are_the_five_of_the_plan() -> None:
    assert set(changes.REOPEN_REASONS) == REOPEN
    assert len(changes.REOPEN_REASONS) == len(REOPEN)


def test_the_frozen_reasons_are_the_old_and_the_new_spelling() -> None:
    assert (changes.FACES_OFF_BEFORE, changes.FACES_OFF_AFTER) == ('faces_disabled', 'stage_off')


def test_the_new_reason_is_the_one_a_photos_row_already_has() -> None:
    assert changes.FACES_OFF_AFTER == STAGE_OFF_REASON


def test_the_columns_are_the_ones_of_the_models() -> None:
    settings = Base.metadata.tables[ProjectSettings.__tablename__]
    videos = Base.metadata.tables[LibraryVideo.__tablename__]
    assert 'video_processing' in settings.c
    assert str(settings.c.video_processing.type) == 'JSONB'
    assert settings.c.video_processing.nullable
    for name, type_name in (
        ('requested_choice', 'JSONB'),
        ('analysed_choice', 'JSONB'),
        ('analysed_stages', 'ARRAY'),
        ('sample_every_s', 'REAL'),
        ('confirmed_losses', 'JSONB'),
        ('refusal_basis', 'TEXT'),
    ):
        assert str(videos.c[name].type).startswith(type_name), name
        assert videos.c[name].nullable, name
    flag = videos.c.reanalyse_from_zero
    assert isinstance(flag.server_default, DefaultClause)
    assert (str(flag.type), flag.nullable, str(flag.server_default.arg)) == (
        'BOOLEAN',
        False,
        'false',
    )
    add = ' '.join(changes.ADD_COLUMNS)
    for column in (
        'video_processing jsonb NULL',
        'requested_choice jsonb NULL',
        'analysed_choice jsonb NULL',
        'analysed_stages text[] NULL',
        'sample_every_s real NULL',
        'reanalyse_from_zero boolean NOT NULL DEFAULT false',
        'confirmed_losses jsonb NULL',
        'refusal_basis text NULL',
    ):
        assert column in add


def test_the_settings_column_is_a_settings_column_so_it_is_written_under_one_revision() -> None:
    assert 'video_processing' in SETTINGS_COLUMNS


def test_the_reopen_index_is_the_partial_index_of_the_model() -> None:
    index = next(
        i
        for i in Base.metadata.tables[AnalysisLedger.__tablename__].indexes
        if i.name == changes.REOPEN_INDEX
    )
    assert [c.name for c in index.columns] == ['project_id', 'kind', 'photo_key']
    where = str(index.dialect_options['postgresql']['where'])
    assert "state IN ('failed', 'skipped')" in where
    assert all(f"'{r}'" in where for r in REOPEN)
    sql = changes.CREATE_REOPEN_INDEX
    assert sql.startswith('CREATE INDEX IF NOT EXISTS ix_analysis_ledger_reopen ON analysis_ledger')
    assert "state IN ('failed', 'skipped')" in sql
    assert all(f"'{r}'" in sql for r in REOPEN)


def test_every_statement_touches_only_a_known_table() -> None:
    for sql in _statements():
        found = set(re.findall(r'\b(?:UPDATE|FROM|INTO|TABLE|JOIN|ONLY)\s+([a-z_]+)', sql))
        assert found <= TABLES, (sql, found - TABLES)


def test_the_stored_stages_move_only_analysed_videos_never_one_that_has_them_already() -> None:
    sql = changes.STAGES_MOVE
    assert 'analysed_at IS NOT NULL' in sql
    assert 'analysed_stages IS NULL' in sql
    assert "kind = 'face_detector' AND l.state = 'done'" in sql
    assert 'video_key BETWEEN :lo AND :hi' in sql
    # canonical order, faces only when the ledger says they ran, never a NULL in the array
    assert re.search(r"'detect',.*CASE WHEN EXISTS.*'faces' END,.*'embed_frame', 'ocr'", sql)
    assert 'array_remove' in sql
    assert (
        'analysed_choice' not in sql
    )  # unknown models stay NULL: "analyzed before choices were recorded"
    assert 'analysed_at IS NOT NULL' in changes.STAGES_BOUNDS


def test_the_ledger_move_is_for_videos_only_and_binds_both_reasons() -> None:
    for sql in (changes.LEDGER_BOUNDS, changes.LEDGER_MOVE):
        assert "media_kind = 'video'" in sql
        assert "kind = 'face_detector'" in sql
        assert "state = 'skipped'" in sql
        assert 'reason = :before' in sql
    assert 'SET reason = :after' in changes.LEDGER_MOVE
    assert 'photo_key BETWEEN :lo AND :hi' in changes.LEDGER_MOVE


def test_the_downgrade_drops_what_the_upgrade_adds() -> None:
    dropped = ' '.join(changes.DROP_COLUMNS)
    for column in (
        'refusal_basis',
        'confirmed_losses',
        'reanalyse_from_zero',
        'sample_every_s',
        'analysed_stages',
        'analysed_choice',
        'requested_choice',
        'video_processing',
    ):
        assert f'DROP COLUMN IF EXISTS {column}' in dropped
    assert changes.DROP_REOPEN_INDEX == 'DROP INDEX IF EXISTS ix_analysis_ledger_reopen'
    assert apply.BATCH == 50_000


def test_a_video_whose_faces_are_off_is_written_with_the_one_reason_of_a_photo() -> None:
    off = analyse_ports.face_ledger_entry(7, 3, faces=False)
    assert (off.state, off.reason) == ('skipped', STAGE_OFF_REASON)
    on = analyse_ports.face_ledger_entry(7, 3, faces=True)
    assert (on.state, on.reason) == ('done', None)
    assert (off.photo_key, off.kind, off.analyser_id) == (7, 'face_detector', 3)


def test_the_nightly_cursor_is_a_project_state_key_and_the_check_lists_it() -> None:
    assert changes.STATE_KEYS_AFTER == PROJECT_STATE_KEYS
    assert changes.CURSOR_KEY == 'video_reopen_cursor'
    assert (*changes.STATE_KEYS_BEFORE, changes.CURSOR_KEY) == changes.STATE_KEYS_AFTER
    widen = ' '.join(changes.WIDEN_STATE_KEYS)
    assert 'DROP CONSTRAINT ck_project_state_key' in widen
    assert "'video_reopen_cursor'" in widen


def test_the_downgrade_deletes_the_cursor_rows_before_the_old_check_returns() -> None:
    narrow = changes.NARROW_STATE_KEYS
    assert narrow[0] == "DELETE FROM project_state WHERE key = 'video_reopen_cursor'"
    assert "'video_reopen_cursor'" not in ' '.join(narrow[1:])
