"""``tests/live/_run.py``: a failed harness call shows its command and stderr in the pytest report."""

from __future__ import annotations

import subprocess
import sys

import pytest

from tests.live._run import CallFailedError, CallTimedOutError, run_logged


def _py(code: str) -> list[str]:
    return [sys.executable, '-I', '-c', code]


def test_a_failed_call_names_the_command_the_status_and_stderr() -> None:
    argv = _py(
        'import sys; print("out " + "line"); sys.stderr.write("port is " + "already allocated"); sys.exit(3)'
    )
    with pytest.raises(CallFailedError) as caught:
        run_logged(argv, timeout=30)
    text = str(caught.value)
    assert 'exit status 3' in text
    assert 'port is already allocated' in text
    assert 'out line' in text
    assert 'import sys' in text  # the command is shown, not only its output
    assert isinstance(caught.value, subprocess.CalledProcessError)


def test_a_timeout_keeps_what_the_call_had_printed() -> None:
    argv = _py(
        'import sys, time; sys.stderr.write("waiting for " + "api\\n"); sys.stderr.flush(); time.sleep(30)'
    )
    with pytest.raises(CallTimedOutError) as caught:
        # the child has to start and print inside it, on a loaded host too
        run_logged(argv, timeout=10)
    assert 'timed out after 10 s' in str(caught.value)
    assert 'waiting for api' in str(caught.value)


def test_check_false_returns_the_process_and_stdin_is_passed() -> None:
    proc = run_logged(
        _py('import sys; data = sys.stdin.read(); print(data.upper()); sys.exit(1)'),
        timeout=30, stdin='abc', check=False,
    )  # fmt: skip
    assert proc.returncode == 1
    assert proc.stdout.strip() == 'ABC'
