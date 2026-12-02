"""``scripts/backup/restore.py``: the offline restore refuses before it makes anything, and says why by its exit code."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from scripts.backup import restore as script
from src.domain import backup_words as words
from src.services.backup import maintenance_writer as writer, restore, swap
from src.utils import maintenance_state


if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def state_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / 'maintenance' / 'state.json'
    path.parent.mkdir()
    monkeypatch.setattr(maintenance_state, 'state_path', lambda: path)
    monkeypatch.setenv('OP_DB_POOLER', 'none')
    monkeypatch.delenv('OP_DB_DIRECT_HOST', raising=False)
    return path


def _nothing_else(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    reached: list[str] = []
    monkeypatch.setattr(script, 'choose', lambda *a, **k: reached.append('choose'))
    monkeypatch.setattr(swap, 'run', lambda *a, **k: reached.append('swap'))
    return reached


def test_a_restore_holding_the_install_refuses_with_exit_2(
    state_file: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    reached = _nothing_else(monkeypatch)
    writer.enter('read_only', 'restore', 'another')
    assert script.main(['--target', 'local', '--run', 'latest']) == script.EXIT_REFUSED
    assert reached == []
    assert words.ERROR_WORDS['restore_running'] in capsys.readouterr().err


def test_a_pooler_in_front_of_the_database_refuses_with_exit_2(
    state_file: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    reached = _nothing_else(monkeypatch)
    monkeypatch.setenv('OP_DB_POOLER', 'pgbouncer')
    assert script.main(['--target', 'local', '--run', 'latest']) == script.EXIT_REFUSED
    assert reached == []
    assert words.ERROR_WORDS['pooler_in_path'] in capsys.readouterr().err


@pytest.mark.parametrize(
    ('raised', 'code'),
    [
        (script.RestoreRefusedError('no such place'), script.EXIT_REFUSED),
        (restore.PrepareError('not_enough_space', words.RESTORE_NO_ROOM), script.EXIT_REFUSED),
        (restore.PrepareError(None, 'pg_restore failed'), script.EXIT_FAILED),
        (swap.SwapStoppedError(5), script.EXIT_FAILED),
    ],
)
def test_each_ending_has_its_exit_code(
    monkeypatch: pytest.MonkeyPatch, raised: Exception, code: int
) -> None:
    def fail(_args: Any) -> Any:
        raise raised

    monkeypatch.setattr(script, 'run', fail)
    assert script.main(['--target', 'local', '--run', 'latest']) == code


def test_a_finished_restore_exits_0_and_a_taken_back_one_exits_1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(script, 'run', lambda _args: 'done')
    assert script.main(['--target', 'local', '--run', 'latest']) == 0
    monkeypatch.setattr(script, 'run', lambda _args: 'rolled_back')
    assert script.main(['--target', 'local', '--run', 'latest']) == script.EXIT_FAILED


@pytest.mark.parametrize(
    ('estimates', 'empty'),
    [({'photos': -1}, True), ({'photos': 0}, True), ({}, True), ({'photos': 12}, False)],
)
def test_fresh_is_only_for_a_library_with_no_photo(estimates: dict[str, int], empty: bool) -> None:
    assert script.library_is_empty(estimates) is empty


def test_target_and_run_are_required() -> None:
    with pytest.raises(SystemExit):
        script.parse_args(['--run', 'latest'])
    args = script.parse_args(['--target', 'local', '--run', 'latest', '--fresh'])
    assert (args.target, args.run, args.fresh) == ('local', 'latest', True)
