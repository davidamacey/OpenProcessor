"""Maintenance mode: the domain module's words and journal rules, and the writer of the file."""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Any

import pytest

from src.domain import maintenance as domain
from src.domain.maintenance import RestoreJournal
from src.services.backup import maintenance_writer as writer
from src.utils import maintenance_state


@pytest.fixture
def state_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / 'maintenance' / 'state.json'
    path.parent.mkdir()
    monkeypatch.setattr(maintenance_state, 'state_path', lambda: path)
    return path


def _journal(step: int = 1) -> RestoreJournal:
    return RestoreJournal(
        run_id='run-1',
        target_id='target-1',
        stamp='20261130T031200Z',
        step=step,
        restore_db='openprocessor_restore_20261130T031200Z',
        before_db='openprocessor_before_20261130T031200Z',
        updated_at='2026-11-30T03:12:00+00:00',
    )


# --- the rules ---------------------------------------------------------------------------------


def test_a_state_a_process_invents_when_it_cannot_read_the_file_is_offline_with_words() -> None:
    state = domain.unreadable_state()
    assert (state.level, state.reason) == ('offline', 'maintenance_unreadable')
    assert state.label
    assert state.message


def test_words_for_an_unknown_reason_are_an_error_not_a_blank() -> None:
    with pytest.raises(ValueError, match='no words'):
        domain.words('read_only', 'mystery')


@pytest.mark.parametrize(
    ('step', 'swapping'), [(0, False), (3, False), (4, True), (5, True), (6, True), (7, False)]
)
def test_the_swap_cannot_be_taken_back_from_steps_4_to_6(step: int, swapping: bool) -> None:
    assert domain.mid_swap(_journal(step)) is swapping
    assert domain.mid_swap(None) is False


# --- the writer ---------------------------------------------------------------------------------


def test_enter_writes_the_file_a_reader_sees(state_file: Path) -> None:
    written = writer.enter('read_only', 'restore', 'run-1', 11)
    assert maintenance_state.load(state_file) == written
    assert written.state.level == 'read_only'
    assert written.state.step == 0
    assert written.state.steps_total == 11
    assert written.state.run_id == 'run-1'
    assert written.state.since
    assert written.state.label
    assert written.state.message


def test_the_file_is_readable_by_another_user_and_leaves_no_temporary_file(
    state_file: Path,
) -> None:
    writer.enter('read_only', 'restore', 'run-1')
    assert stat.S_IMODE(state_file.stat().st_mode) == 0o644
    assert [p.name for p in state_file.parent.iterdir()] == ['state.json']


def test_a_write_that_fails_leaves_the_old_file_whole_and_no_temporary_file(
    state_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    writer.enter('read_only', 'restore', 'run-1')
    before = state_file.read_bytes()

    def broken(self: Path, target: Any) -> None:
        raise OSError('disk full')

    monkeypatch.setattr(Path, 'replace', broken)
    with pytest.raises(OSError, match='disk full'):
        writer.advance(2, 'offline')
    monkeypatch.undo()
    assert state_file.read_bytes() == before
    assert [p.name for p in state_file.parent.iterdir()] == ['state.json']


def test_the_file_and_its_folder_are_both_synced_to_disk(
    state_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced: list[bool] = []
    real = os.fsync

    def spy(fd: int) -> None:
        synced.append(stat.S_ISDIR(os.fstat(fd).st_mode))
        real(fd)

    monkeypatch.setattr(os, 'fsync', spy)
    writer.enter('read_only', 'restore', 'run-1')
    assert synced == [False, True]


def test_advance_moves_the_step_and_level_keeps_since_and_stamps_the_journal(
    state_file: Path,
) -> None:
    first = writer.enter('read_only', 'restore', 'run-1', 11)
    moved = writer.advance(4, 'offline', _journal(4))
    assert (moved.state.level, moved.state.step) == ('offline', 4)
    assert moved.state.since == first.state.since
    assert moved.state.run_id == 'run-1'
    assert moved.state.label != first.state.label
    assert moved.journal is not None
    assert moved.journal.updated_at != '2026-11-30T03:12:00+00:00'
    assert maintenance_state.load(state_file) == moved


def test_advance_without_maintenance_is_refused(state_file: Path) -> None:
    with pytest.raises(writer.MaintenanceWriteError, match='not on'):
        writer.advance(1, 'offline')


def test_advance_past_the_last_step_is_refused(state_file: Path) -> None:
    writer.enter('read_only', 'restore', 'run-1', 11)
    with pytest.raises(writer.MaintenanceWriteError, match='outside'):
        writer.advance(12, 'offline')


@pytest.mark.parametrize('level', ['off', 'sideways'])
def test_enter_refuses_a_level_that_is_not_read_only_or_offline(
    state_file: Path, level: str
) -> None:
    with pytest.raises(writer.MaintenanceWriteError, match='level'):
        writer.enter(level, 'restore', 'run-1')
    assert not state_file.exists()


def test_enter_refuses_a_reason_it_has_no_words_for(state_file: Path) -> None:
    with pytest.raises(writer.MaintenanceWriteError, match='no words'):
        writer.enter('read_only', 'mystery', 'run-1')
    assert not state_file.exists()


def test_a_second_run_cannot_take_the_mode_but_the_same_run_may_enter_again(
    state_file: Path,
) -> None:
    first = writer.enter('read_only', 'restore', 'run-1')
    with pytest.raises(writer.MaintenanceWriteError, match='already on'):
        writer.enter('read_only', 'restore', 'run-2')
    again = writer.enter('offline', 'restore', 'run-1')
    assert again.state.since == first.state.since


def test_enter_creates_the_folder_when_the_writer_starts_on_an_empty_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / 'fresh' / 'maintenance' / 'state.json'
    monkeypatch.setattr(maintenance_state, 'state_path', lambda: path)
    writer.enter('read_only', 'restore', 'run-1')
    assert path.is_file()


def test_leave_removes_the_file_and_is_a_no_op_when_there_is_none(state_file: Path) -> None:
    writer.enter('read_only', 'restore', 'run-1')
    writer.leave()
    assert not state_file.exists()
    writer.leave()


@pytest.mark.parametrize('step', [4, 5, 6])
def test_leave_is_refused_in_the_middle_of_the_swap(state_file: Path, step: int) -> None:
    writer.enter('read_only', 'restore', 'run-1')
    writer.advance(step, 'offline', _journal(step))
    with pytest.raises(writer.MaintenanceWriteError, match='middle'):
        writer.leave()
    assert state_file.is_file()


@pytest.mark.parametrize('step', [0, 3, 7, 11])
def test_leave_is_allowed_outside_the_swap(state_file: Path, step: int) -> None:
    writer.enter('read_only', 'restore', 'run-1')
    writer.advance(step, 'offline', _journal(step))
    writer.leave()
    assert not state_file.exists()


def test_leave_with_an_unreadable_file_is_refused_because_the_journal_cannot_be_checked(
    state_file: Path,
) -> None:
    state_file.write_text('{"state": ', encoding='utf-8')
    with pytest.raises(writer.MaintenanceWriteError, match='cannot be read'):
        writer.leave()
    assert state_file.is_file()
