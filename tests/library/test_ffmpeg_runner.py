"""The ffmpeg runner: a hardened argv, a scrubbed child, bounded pipes, and a group that dies with its job.

ffmpeg is replaced by ``tests/fakes/fake_ffmpeg.py``; every wait is bounded inside the test.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import get_args

import pytest
from fakes import fake_ffmpeg

from src.services.library.video import ffmpeg


@pytest.fixture(autouse=True)
def _fake(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ffmpeg, 'FFMPEG', str(fake_ffmpeg.PATH))


def _run(*args: str, timeout_s: float = 10, **kwargs):
    return ffmpeg.run(list(args), timeout_s=timeout_s, **kwargs)


def test_command_starts_with_the_parent_death_launcher_and_the_base_flags() -> None:
    command = ffmpeg.command_line(['-i', 'x'])
    assert Path(command[0]).name == 'setpriv'
    assert command[1:4] == ['--pdeathsig', 'TERM', '--']
    assert command[4] == str(fake_ffmpeg.PATH)
    assert command[5:11] == [
        '-nostdin',
        '-hide_banner',
        '-loglevel',
        'error',
        '-progress',
        'pipe:1',
    ]
    assert command[-2:] == ['-i', 'x']


def test_input_args_whitelist_the_file_protocol_and_force_the_demuxer_before_the_input() -> None:
    args = ffmpeg.input_args('mov', Path('/data/source/a.mp4'))
    assert args == ['-protocol_whitelist', 'file', '-f', 'mov', '-i', '/data/source/a.mp4']
    assert 'enable_drefs' not in ' '.join(args)


def test_a_null_container_is_refused_before_any_argv_is_built() -> None:
    with pytest.raises(ffmpeg.InputRefusedError) as refused:
        ffmpeg.input_args(None, Path('/data/a.mp4'))
    assert refused.value.reason == 'unsupported_input'


def test_a_relative_input_is_refused() -> None:
    with pytest.raises(ffmpeg.InputRefusedError):
        ffmpeg.input_args('mp4', Path('-i'))


def test_a_missing_launcher_or_binary_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ffmpeg, 'FFMPEG', '/nonexistent/ffmpeg')
    with pytest.raises(ffmpeg.FfmpegUnavailableError):
        _run()
    monkeypatch.setattr(ffmpeg, 'FFMPEG', str(fake_ffmpeg.PATH))
    monkeypatch.setattr(ffmpeg.shutil, 'which', lambda _name: None)
    with pytest.raises(ffmpeg.FfmpegUnavailableError, match='setpriv'):
        _run()


def test_the_child_environment_holds_no_database_queue_or_password_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_DB_HOST', 'db')
    monkeypatch.setenv('OP_QUEUE_URL', 'redis://x')
    monkeypatch.setenv('SOME_PASSWORD_FILE', '/run/secrets/x')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '2')
    monkeypatch.setenv('NVIDIA_DRIVER_CAPABILITIES', 'video')
    dump = tmp_path / 'env.json'
    assert _run('--fake-dump-env', str(dump)).ok
    seen = json.loads(dump.read_text())
    assert not [k for k in seen if k.startswith(('OP_DB_', 'OP_QUEUE_')) or 'PASSWORD' in k]
    assert seen['CUDA_VISIBLE_DEVICES'] == '2'
    assert seen['NVIDIA_DRIVER_CAPABILITIES'] == 'video'
    assert 'PATH' in seen


def test_nothing_is_read_from_stdin(tmp_path: Path) -> None:
    seen = tmp_path / 'stdin'
    assert _run('--fake-stdin-eof', str(seen)).ok
    assert seen.read_text() == 'eof'


def test_the_first_stdout_line_is_kept_for_the_version_check() -> None:
    result = _run('--fake-stdout', 'ffmpeg version 7.1', '--fake-progress', '1')
    assert result.first_line == 'ffmpeg version 7.1'


def test_progress_lines_become_seconds_and_other_lines_are_ignored() -> None:
    seconds: list[float] = []
    result = _run('--fake-progress', '3', on_progress=seconds.append)
    assert result.ok
    assert seconds == [1.0, 2.0, 3.0]


def test_a_nonzero_exit_is_a_failure_with_a_closed_reason_and_no_text_in_it() -> None:
    line = 'Error opening /data/store/projects/7/x.mp4: Invalid data found when processing input'
    result = _run('--fake-exit', '1', '--fake-stderr', line)
    assert not result.ok
    assert line in result.stderr_tail
    reason = ffmpeg.classify(
        result.returncode, result.stderr_tail, result.timed_out, result.cancelled
    )
    assert reason == 'unsupported_input'
    assert reason in get_args(ffmpeg.FailureReason)
    assert '/' not in reason


@pytest.mark.parametrize(
    ('stderr', 'reason'),
    [
        ('x.mp4: No such file or directory', 'source_unreadable'),
        ('Error writing trailer: No space left on device', 'out_of_space'),
        ('Unknown encoder h264_nvenc', 'encoder_unavailable'),
        ('moov atom not found', 'unsupported_input'),
    ],
)
def test_classify_maps_ffmpegs_words_to_the_closed_set(stderr: str, reason: str) -> None:
    assert ffmpeg.classify(1, stderr, False, False) == reason


def test_classify_prefers_cancel_and_timeout_and_refuses_a_success() -> None:
    assert ffmpeg.classify(-15, 'No space left on device', False, True) == 'cancelled'
    assert ffmpeg.classify(-15, '', True, False) == 'timeout'
    with pytest.raises(ValueError, match='succeeded'):
        ffmpeg.classify(0, '', False, False)


def test_every_reason_classify_can_return_is_a_stored_failure() -> None:
    from src.db.models.library import PLAYABLE_FAILURES

    assert set(get_args(ffmpeg.FailureReason)) <= set(PLAYABLE_FAILURES)


def test_a_megabyte_of_stderr_does_not_block_the_run_and_only_the_tail_is_kept() -> None:
    started = time.monotonic()
    result = _run('--fake-stderr-bytes', '1000000', '--fake-stderr', 'END')
    assert time.monotonic() - started < 5
    assert result.ok
    assert len(result.stderr_tail) <= ffmpeg.STDERR_KEEP_BYTES
    assert result.stderr_tail.endswith('END\n')


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        stat = Path(f'/proc/{pid}/stat').read_text()
    except (FileNotFoundError, ProcessLookupError):
        return False  # exited between the signal check and the read
    return stat.split(')')[-1].split()[0] != 'Z'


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
    assert ffmpeg.classify(result.returncode, result.stderr_tail, True, False) == 'timeout'
    assert _wait_gone(int(pidfile.read_text()))


def test_a_cancel_seen_at_a_progress_line_stops_the_run(tmp_path: Path) -> None:
    seen: list[float] = []
    started = time.monotonic()
    result = _run(
        '--fake-progress',
        '5',
        '--fake-sleep',
        '30',
        on_progress=seen.append,
        cancelled=lambda: len(seen) >= 2,
    )
    assert time.monotonic() - started < 5
    assert result.cancelled
    assert not result.timed_out


def test_a_cancel_stops_a_child_that_prints_nothing() -> None:
    started = time.monotonic()
    result = _run('--fake-sleep', '30', cancelled=lambda: time.monotonic() - started > 0.5)
    assert result.cancelled
    assert time.monotonic() - started < 5


def test_an_exception_in_a_callback_still_ends_the_child(tmp_path: Path) -> None:
    pidfile = tmp_path / 'pid'

    def boom(_seconds: float) -> None:
        raise RuntimeError('callback failed')

    with pytest.raises(RuntimeError, match='callback failed'):
        _run(
            '--fake-grandchild',
            str(pidfile),
            '--fake-progress',
            '1',
            '--fake-sleep',
            '30',
            on_progress=boom,
        )
    assert _wait_gone(int(pidfile.read_text()))


def test_the_child_dies_with_its_parent_thread_pdeathsig(tmp_path: Path) -> None:
    pidfile = tmp_path / 'child.pid'
    code = (
        'import sys, threading\n'
        'sys.path[:0] = [sys.argv[1], sys.argv[2]]\n'
        'from src.services.library.video import ffmpeg\n'
        'ffmpeg.FFMPEG = sys.argv[3]\n'
        'import subprocess, os\n'
        'cmd = ffmpeg.command_line(["--fake-sleep", "30", "--fake-pid", sys.argv[4]])\n'
        'subprocess.Popen(cmd, start_new_session=True, env=ffmpeg.child_env())\n'
        # die only once the child runs: a fixed wait raced its interpreter's start under load
        'import time, pathlib\n'
        'ran = pathlib.Path(sys.argv[4])\n'
        'while not (ran.exists() and ran.read_text()):\n'
        '    time.sleep(0.02)\n'
        'os._exit(0)\n'
    )
    root = Path(__file__).resolve().parents[2]
    subprocess.run(  # nosec B603  the interpreter running these tests
        [
            sys.executable,
            '-c',
            code,
            str(root),
            str(root / 'tests'),
            str(fake_ffmpeg.PATH),
            str(pidfile),
        ],
        check=True,
        timeout=20,
    )
    assert _wait_gone(int(pidfile.read_text()), within_s=5)
