"""The harness's bounded runner ends a stuck run by name and leaves no process of it behind.

A test that drives the installer (bash, ``curl | bash``, a shimmed ``docker``) may have a child that
outlives the script and keeps the capture pipe open. ``subprocess.run(timeout=...)`` kills only the
child it started, so that grandchild kept the run waiting and kept running after the test failed
(``run_bounded``, ``tests/installer/installer_harness.py``).
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import pytest
from installer_harness import run_bounded


LIMIT_S = 2
# The script ends first in the second case: only the grandchild still holds the pipe.
GRANDCHILD_SCRIPTS = {
    'the script waits for it': 'sleep 300 & echo $! > "$PIDFILE"; wait',
    'the script has exited': 'sleep 300 & echo $! > "$PIDFILE"',
}


def _alive(pid: int) -> bool:
    try:
        state = (Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()[0]
    except (
        FileNotFoundError,
        ProcessLookupError,
    ):  # ESRCH: it went away between the open and the read
        return False
    return state != 'Z'


@pytest.mark.parametrize('script', GRANDCHILD_SCRIPTS.values(), ids=GRANDCHILD_SCRIPTS.keys())
def test_a_run_past_its_time_fails_by_name_and_kills_the_grandchild(
    script: str, tmp_path: Path
) -> None:
    pidfile = tmp_path / 'pid'
    with pytest.raises(subprocess.TimeoutExpired) as caught:
        run_bounded(
            ['bash', '-c', script], timeout=LIMIT_S, env={**os.environ, 'PIDFILE': str(pidfile)}
        )
    assert 'sleep 300' in str(caught.value.cmd)
    grandchild = int(pidfile.read_text())
    deadline = time.monotonic() + 5
    while _alive(grandchild) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _alive(grandchild)


def test_a_run_that_ends_returns_its_output_and_code() -> None:
    done = run_bounded(['bash', '-c', 'echo out; echo err >&2; exit 3'], timeout=LIMIT_S)
    assert (done.returncode, done.stdout, done.stderr) == (3, 'out\n', 'err\n')
