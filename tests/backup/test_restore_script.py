"""``scripts/backup/restore.py``: the offline restore refuses before it makes anything, and says why by its exit code."""

from __future__ import annotations

import contextlib
import uuid
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from scripts.backup import restore as script
from src.domain import backup_words as words
from src.services.backup import maintenance_writer as writer, restore, swap
from src.utils import maintenance_state


if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True)
class _NoDeps:
    send_swap: Any
    drain: Any = None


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


@pytest.mark.parametrize(
    ('detail', 'said'),
    [
        (
            {'originals_not_in_copy': 1, 'originals_not_in_copy_keys': ['store/a/one.jpg']},
            '1 original file could not be put back',
        ),
        ({'originals_not_in_copy': 0}, None),
        (OSError('the row cannot be read'), None),
    ],
)
def test_the_offline_restore_prints_the_originals_it_could_not_put_back(
    state_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    detail: dict[str, Any] | OSError,
    said: str | None,
) -> None:
    target = SimpleNamespace(target_id=uuid.uuid4(), name='local')
    chosen = SimpleNamespace(target=target, point=object(), live_targets=())
    asked: list[Any] = []

    async def choose(*_a: Any, **_k: Any) -> Any:
        return chosen

    async def restore_detail(target_id: Any, run_id: Any) -> dict[str, Any]:
        asked.append(target_id)
        if isinstance(detail, OSError):
            raise detail
        return detail

    async def run_body(body: Any, *_a: Any, **_k: Any) -> Any:
        return await body

    @contextlib.contextmanager
    def scratch(_name: str) -> Any:
        yield SimpleNamespace(path=state_file.parent)

    monkeypatch.setattr(script, 'choose', choose)
    monkeypatch.setattr(script, 'run_with_engine', run_body)
    monkeypatch.setattr(script, 'ScratchFolder', scratch)
    monkeypatch.setattr(script.targets, 'restic_client_for', lambda _t: object())
    monkeypatch.setattr(restore, 'with_manifest', lambda request, *_a: request)
    monkeypatch.setattr(
        restore,
        'LiveDeps',
        lambda *_a: SimpleNamespace(deps=lambda: _NoDeps(send_swap=lambda _r: None)),
    )
    monkeypatch.setattr(restore, 'prepare', lambda *_a: None)
    monkeypatch.setattr(swap, 'swap_deps', lambda _s: None)
    monkeypatch.setattr(swap, 'run', lambda _deps: 'done')
    monkeypatch.setattr(script.restore_files, 'restore_detail', restore_detail)

    assert script.main(['--target', 'local', '--run', 'latest']) == 0
    out, err = capsys.readouterr()
    assert ('could not be read (OSError)' in err) == isinstance(detail, OSError)
    assert asked == [target.target_id]
    assert 'restore done' in out
    if said is None:
        assert 'could not be put back' not in out
    else:
        assert said in out
        assert 'one.jpg' in out
