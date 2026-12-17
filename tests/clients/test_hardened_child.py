"""The hardened child runner: a scrubbed child, bounded pipes, a group that dies with its job.

The child is ``tests/fakes/fake_ffmpeg.py`` (any program that obeys ``--fake-*`` will do); every
wait is bounded inside the test.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
from fakes import fake_ffmpeg

from src.clients import hardened_child as hc


def _run(*args: str, timeout_s: float = 10, **kwargs):
    env = kwargs.pop('env', hc.scrubbed_env(names=('PATH',)))
    command = [*hc.launch_prefix(), str(fake_ffmpeg.PATH), *args]
    return hc.run_command(command, env=env, timeout_s=timeout_s, **kwargs)


def test_the_launcher_sets_the_parent_death_signal_before_the_program() -> None:
    prefix = hc.launch_prefix()
    assert Path(prefix[0]).name == 'setpriv'
    assert prefix[1:] == ['--pdeathsig', 'TERM', '--']


def test_a_missing_launcher_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hc.shutil, 'which', lambda _name: None)
    with pytest.raises(hc.ChildUnavailableError, match='setpriv'):
        hc.launch_prefix()


def test_a_program_that_cannot_start_fails_closed() -> None:
    command = [*hc.launch_prefix(), '/nonexistent/program']
    # setpriv itself starts, then fails to exec: the run ends with its non-zero exit
    result = hc.run_command(command, env={}, timeout_s=5)
    assert not result.ok
    with pytest.raises(hc.ChildUnavailableError):
        hc.run_command(['/nonexistent/launcher'], env={}, timeout_s=5)


def test_the_environment_holds_only_the_names_and_prefixes_the_caller_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_DB_HOST', 'db')
    monkeypatch.setenv('SOME_PASSWORD_FILE', '/run/secrets/x')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '2')
    monkeypatch.setenv('NVIDIA_DRIVER_CAPABILITIES', 'video')
    assert set(hc.scrubbed_env(names=('PATH',))) == {'PATH'}
    env = hc.scrubbed_env(names=('PATH',), prefixes=('CUDA_', 'NVIDIA_'))
    assert env['CUDA_VISIBLE_DEVICES'] == '2'
    assert env['NVIDIA_DRIVER_CAPABILITIES'] == 'video'
    assert not [k for k in env if k.startswith('OP_') or 'PASSWORD' in k]
    dump = tmp_path / 'env.json'
    assert _run('--fake-dump-env', str(dump)).ok
    assert set(json.loads(dump.read_text())) <= {'PATH', 'LC_CTYPE'}


def test_nothing_is_read_from_stdin(tmp_path: Path) -> None:
    seen = tmp_path / 'stdin'
    assert _run('--fake-stdin-eof', str(seen)).ok
    assert seen.read_text() == 'eof'


def test_stdout_is_collected_up_to_the_bound() -> None:
    result = _run('--fake-stdout', '{"ok": true}', collect_stdout_bytes=1024)
    assert result.ok
    assert result.stdout == b'{"ok": true}\n'
    assert not result.stdout_truncated


def test_stdout_past_the_bound_is_cut_and_flagged_and_the_child_still_ends() -> None:
    result = _run('--fake-stdout', 'x' * 5000, collect_stdout_bytes=100)
    assert result.ok
    assert result.stdout == b'x' * 100
    assert result.stdout_truncated


def test_nothing_is_collected_when_no_bound_is_given() -> None:
    result = _run('--fake-stdout', 'hello')
    assert result.stdout == b''
    assert result.first_line == 'hello'


def test_each_stdout_line_goes_to_the_callback() -> None:
    lines: list[bytes] = []
    result = _run('--fake-progress', '2', on_stdout_line=lines.append)
    assert result.ok
    assert b'out_time_us=1000000' in lines
    assert all(b'\n' not in line for line in lines)


def test_a_megabyte_of_stderr_does_not_block_the_run_and_only_the_tail_is_kept() -> None:
    started = time.monotonic()
    result = _run('--fake-stderr-bytes', '1000000', '--fake-stderr', 'END', stderr_keep_bytes=4096)
    assert time.monotonic() - started < 5
    assert result.ok
    assert len(result.stderr_tail) <= 4096
    assert result.stderr_tail.endswith('END\n')


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        state = Path(f'/proc/{pid}/stat').read_text().split(')')[-1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        return False  # gone between the signal check and the read (the kernel answers ESRCH for a dying pid)
    return state != 'Z'


def _wait_gone(pid: int, within_s: float = 3.0) -> bool:
    deadline = time.monotonic() + within_s
    while time.monotonic() < deadline:
        if not _alive(pid):
            return True
        time.sleep(0.05)
    return False


def test_the_timeout_kills_the_child_and_its_grandchild(tmp_path: Path) -> None:
    pidfile = tmp_path / 'pid'
    started = time.monotonic()
    result = _run('--fake-grandchild', str(pidfile), '--fake-sleep', '30', timeout_s=1.0)
    assert time.monotonic() - started < 5
    assert result.timed_out
    assert not result.ok
    assert _wait_gone(int(pidfile.read_text()))


def test_a_cancel_stops_a_child_that_prints_nothing(tmp_path: Path) -> None:
    pidfile = tmp_path / 'pid'
    cancelled_at: list[float] = []

    # Cancel once the child has really started (its pid file exists): a fixed delay from launch
    # can fire before a loaded host has started the interpreter, and then there is no pid file.
    # The promptness bar is timed from that first cancel, so host start-up time does not count.
    def cancel_once_started() -> bool:
        if not cancelled_at and pidfile.exists() and pidfile.stat().st_size > 0:
            cancelled_at.append(time.monotonic())
        return bool(cancelled_at)

    result = _run(
        '--fake-grandchild',
        str(pidfile),
        '--fake-sleep',
        '30',
        timeout_s=60,
        cancelled=cancel_once_started,
    )
    assert result.cancelled
    assert not result.timed_out
    assert time.monotonic() - cancelled_at[0] < 5
    assert _wait_gone(int(pidfile.read_text()))


def test_an_exception_in_the_line_callback_still_ends_the_child(tmp_path: Path) -> None:
    pidfile = tmp_path / 'pid'

    def boom(_line: bytes) -> None:
        raise RuntimeError('callback failed')

    with pytest.raises(RuntimeError, match='callback failed'):
        _run(
            '--fake-grandchild',
            str(pidfile),
            '--fake-progress',
            '1',
            '--fake-sleep',
            '30',
            on_stdout_line=boom,
        )
    assert _wait_gone(int(pidfile.read_text()))
