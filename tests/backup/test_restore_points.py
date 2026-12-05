"""Restore points and run pages: the confirm phrase, the estimate, the changes since, and the cursors.

Offline: rows are built by hand. The statements and the pages over a real table are in
``tests/db/test_backup_pages_db.py`` and ``tests/db/test_backup_plans.py`` (pending the wave run).
"""

from __future__ import annotations

import datetime as dt
import uuid

import pytest

from src.db.repos.backup_runs import RunRow
from src.db.repos.backup_targets import TargetRow
from src.domain import backup_words as words
from src.services.backup import targets
from src.services.curation.list_cursor import CursorError, encode_cursor


NOW = dt.datetime(2026, 12, 1, 12, 0, tzinfo=dt.UTC)
TAKEN = dt.datetime(2026, 11, 30, 3, 9, tzinfo=dt.UTC)
TARGET_ID = uuid.UUID('7c1e5a40-92d3-4b6f-8a1c-5e0d2f9b3a64')


def _target(**over: object) -> TargetRow:
    base: dict[str, object] = {
        'target_key': 1,
        'target_id': TARGET_ID,
        'name': 'local',
        'kind': 'local',
        'repository': '/backup/local/repository',
        'enabled': True,
        'time_zone': 'UTC',
        'schedule_hour': 3,
        'every_hours': 24,
        'keep_daily': 14,
        'keep_weekly': 8,
        'keep_monthly': 12,
        'include_originals': False,
        'include_state_files': True,
        'include_promoted_models': True,
        'include_install_files': False,
        'include_sources': [],
        'verify_every_days': 7,
        'check_next_group': 1,
        'check_groups': 28,
    }
    base.update(over)
    return TargetRow(**base)  # type: ignore[arg-type]


def _run(**over: object) -> RunRow:
    base: dict[str, object] = {
        'run_key': 10,
        'run_id': uuid.UUID('2b9f6d18-4c07-4e35-a3d1-8f6e0c7b5d92'),
        'target_key': 1,
        'target_id': TARGET_ID,
        'job_id': None,
        'kind': 'backup',
        'status': 'succeeded',
        'started_at': TAKEN - dt.timedelta(minutes=9),
        'finished_at': TAKEN,
        'db_snapshot': 'abcd',
        'files_snapshots': ['e1'],
        'schema_revision': '0034_library_backup',
        'manifest': {
            'row_counts': {'photos': 52_000, 'claims': 3_000},
            'bytes_total': 20_000_000_000,
            'promoted_models': ['vehicles', 'faces'],
        },
        'bytes_added': 1,
        'error_code': None,
        'verified_at': None,
        'verify': None,
        'forgotten_at': None,
        'detail': None,
    }
    base.update(over)
    return RunRow(**base)  # type: ignore[arg-type]


# --- the words -------------------------------------------------------------------------------------------


def test_the_confirm_phrase_is_the_moment_in_the_targets_zone_in_words() -> None:
    moment = dt.datetime(2026, 11, 30, 3, 9, tzinfo=dt.UTC)
    assert words.moment_words(moment, 'UTC') == 'Monday 30 November 2026, 03:09'
    assert words.moment_words(moment, 'Asia/Tokyo') == 'Monday 30 November 2026, 12:09'
    assert words.moment_words(moment, 'America/Los_Angeles') == 'Sunday 29 November 2026, 19:09'


@pytest.mark.parametrize(
    ('n', 'said'), [(0, 0), (7, 7), (99, 99), (123, 120), (1_234, 1_200), (52_310, 52_000)]
)
def test_about_keeps_two_significant_figures(n: int, said: int) -> None:
    assert words.about(n) == said


@pytest.mark.parametrize(
    ('photos', 'decisions', 'sentence'),
    [
        (120, 40, 'About 120 photos and 40 decisions you added since then.'),
        (120, -40, 'About 120 photos you added since then.'),
        (-120, 40, 'About 40 decisions you added since then.'),
        (-120, -40, 'Nothing you added since then.'),
        (0, 0, 'Nothing you added since then.'),
        (1, 0, 'About 1 photo you added since then.'),
        (52_310, 0, 'About 52,000 photos you added since then.'),
    ],
)
def test_what_going_back_loses_counts_only_the_growth_and_names_it_lost_work(
    photos: int, decisions: int, sentence: str
) -> None:
    assert words.lost_sentence(photos, decisions, since='then') == sentence


def test_a_point_summary_names_photos_and_models() -> None:
    assert words.point_summary(52_310, 3) == '52,310 photos and 3 trained models.'
    assert words.point_summary(1, 1) == '1 photo and 1 trained model.'
    assert words.point_summary(None, 0) == ''
    assert words.point_summary(5, 0) == '5 photos.'


# --- a restore point --------------------------------------------------------------------------------------


def test_a_restore_point_serves_its_time_label_and_the_phrase_a_person_types() -> None:
    point = targets.restore_point_wire(
        _run(), _target(time_zone='Asia/Tokyo'), estimate=None, now_counts=None
    )
    assert point.taken_at == '2026-11-30T03:09:00Z'
    assert point.label == 'Monday 30 November 2026, 12:09'
    assert point.confirm_phrase == words.RESTORE_CONFIRM_WORD == 'restore'


def test_a_restore_point_serves_its_size_and_what_it_holds() -> None:
    point = targets.restore_point_wire(_run(), _target(), estimate=None, now_counts=None)
    assert point.size_bytes == 20_000_000_000
    assert point.summary == '52,000 photos and 2 trained models.'
    assert point.run_id == str(_run().run_id)


def test_a_point_without_a_manifest_has_no_size_and_no_summary() -> None:
    point = targets.restore_point_wire(
        _run(manifest=None), _target(), estimate=None, now_counts=None
    )
    assert point.size_bytes == 0
    assert point.summary == ''
    assert point.lost_by_restoring is None


def test_a_verified_point_says_so() -> None:
    checked = TAKEN + dt.timedelta(minutes=30)
    point = targets.restore_point_wire(
        _run(verified_at=checked), _target(), estimate=None, now_counts=None
    )
    assert point.verified is True
    assert point.verified_at == '2026-11-30T03:39:00Z'
    assert (
        targets.restore_point_wire(_run(), _target(), estimate=None, now_counts=None).verified
        is False
    )


def test_a_restore_point_says_what_restoring_it_loses_from_the_growth_since_its_manifest() -> None:
    point = targets.restore_point_wire(
        _run(), _target(), estimate=None, now_counts={'photos': 52_120, 'claims': 3_040}
    )
    assert (
        point.lost_by_restoring
        == 'About 120 photos and 40 decisions you added since this copy was made.'
    )


def test_a_restore_point_says_nothing_is_lost_when_the_library_has_not_grown() -> None:
    point = targets.restore_point_wire(
        _run(), _target(), estimate=None, now_counts={'photos': 52_000, 'claims': 3_000}
    )
    assert point.lost_by_restoring == 'Nothing you added since this copy was made.'


def test_what_restoring_loses_is_null_when_the_catalog_has_no_estimate_yet() -> None:
    point = targets.restore_point_wire(
        _run(), _target(), estimate=None, now_counts={'photos': -1, 'claims': 5}
    )
    assert point.lost_by_restoring is None
    point = targets.restore_point_wire(_run(), _target(), estimate=None, now_counts=None)
    assert point.lost_by_restoring is None


def test_a_restore_point_serves_what_the_person_can_do_while_it_runs() -> None:
    point = targets.restore_point_wire(_run(), _target(), estimate=None, now_counts=None)
    assert point.while_running == words.RESTORE_WHILE_RUNNING
    assert 'looked at but not changed' in point.while_running


def test_the_estimate_scales_the_last_restores_time_by_size_and_rounds_up_to_minutes() -> None:
    last = targets.LastRestore(seconds=600.0, size_bytes=10_000_000_000)
    point = targets.restore_point_wire(_run(), _target(), estimate=last, now_counts=None)
    assert point.estimate_minutes == 20  # 20 GB is twice 10 GB: 1,200 s
    small = targets.LastRestore(seconds=61.0, size_bytes=20_000_000_000)
    assert (
        targets.restore_point_wire(
            _run(), _target(), estimate=small, now_counts=None
        ).estimate_minutes
        == 2
    )


def test_no_estimate_before_a_measured_restore_or_without_its_size() -> None:
    assert (
        targets.restore_point_wire(
            _run(), _target(), estimate=None, now_counts=None
        ).estimate_minutes
        is None
    )
    unsized = targets.LastRestore(seconds=600.0, size_bytes=0)
    assert (
        targets.restore_point_wire(
            _run(), _target(), estimate=unsized, now_counts=None
        ).estimate_minutes
        is None
    )
    no_size = _run(manifest={'row_counts': {'photos': 1}})
    last = targets.LastRestore(seconds=600.0, size_bytes=1_000)
    assert (
        targets.restore_point_wire(
            no_size, _target(), estimate=last, now_counts=None
        ).estimate_minutes
        is None
    )


def test_the_last_restore_is_read_from_a_finished_restore_rows_time_and_recorded_size() -> None:
    row = _run(
        kind='restore',
        started_at=TAKEN,
        finished_at=TAKEN + dt.timedelta(minutes=10),
        detail={'size_bytes': 5_000_000_000},
    )
    assert targets.last_restore_of(row) == targets.LastRestore(600.0, 5_000_000_000)
    assert targets.last_restore_of(_run(kind='restore', detail=None)) is None
    assert (
        targets.last_restore_of(_run(kind='restore', finished_at=None, detail={'size_bytes': 1}))
        is None
    )
    assert targets.last_restore_of(None) is None


# --- the cursors -----------------------------------------------------------------------------------------


def test_a_runs_cursor_round_trips_the_run_key_and_refuses_another_lists_cursor() -> None:
    cursor = targets.run_cursor(41)
    assert targets.after_of(cursor) == 41
    assert targets.after_of(None) == targets.FIRST_PAGE
    with pytest.raises(CursorError):
        targets.after_of(encode_cursor('some-other-list', [41]))
    with pytest.raises(CursorError):
        targets.after_of('not a cursor')


def test_a_page_has_a_next_cursor_only_when_a_row_was_left() -> None:
    rows = [_run(run_key=k) for k in (9, 8, 7)]
    page, cursor = targets.page_of(rows, 2)
    assert [r.run_key for r in page] == [9, 8]
    assert targets.after_of(cursor) == 8
    page, cursor = targets.page_of(rows, 3)
    assert len(page) == 3
    assert cursor is None


# --- a partial run is a restore point ---------------------------------------------------------------------

GOOD_STATUSES = "status IN ('succeeded', 'partial')"


def test_a_succeeded_point_has_no_note_and_a_partial_one_names_the_files_it_missed() -> None:
    assert targets.restore_point_wire(_run(), _target(), estimate=None, now_counts=None).note == ''
    partial = _run(
        status='partial',
        manifest={'row_counts': {'photos': 5}, 'unreadable': ['/s/originals/aa/one.jpg']},
    )
    point = targets.restore_point_wire(partial, _target(), estimate=None, now_counts=None)
    assert point.note == words.partial_message(['one.jpg'])
    assert 'one.jpg' in point.note


def test_every_statement_that_picks_a_restore_point_takes_succeeded_and_partial_runs() -> None:
    from src.db.repos import backup_runs as repo

    for statement in (repo.R2_POINTS_SQL, repo.R2_COUNT_SQL, repo.R6_LAST_SUCCESS_SQL):
        assert GOOD_STATUSES in statement, statement
        assert "status = 'succeeded'" not in statement, statement
