"""The restart back-off of the combined container's members (``docker/app/lib/member.sh``), run for real.

s6-supervise restarts a longrun at once and adds no back-off
(https://skarnet.org/software/s6/servicedir.html), so a member that dies at start would loop once a
second. ``member_finish`` (a member's ``finish`` script) records each exit and ``member_backoff_wait``
(its ``run`` script) sleeps 5, 10, 20, 40 and 60 s as the exits of the last 60 s pile up. The tests
source the library under ``sh`` with a ``sleep`` that only writes down what it was asked for.
"""

from __future__ import annotations

import os
import re
import stat
import subprocess
import time
from pathlib import Path

import pytest

from compose._members import run_text


ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT / 'deploy' / 'compose' / 'docker-compose.home.yml'
LIBRARY = ROOT / 'docker' / 'app' / 'lib' / 'member.sh'


@pytest.fixture
def sandbox(tmp_path: Path) -> dict[str, str]:
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    fake_sleep = bin_dir / 'sleep'
    fake_sleep.write_text(f'#!/bin/sh\necho "$1" >> "{tmp_path}/slept"\n')
    fake_sleep.chmod(fake_sleep.stat().st_mode | stat.S_IXUSR)
    return {
        'PATH': f'{bin_dir}:{os.environ["PATH"]}',
        'BACKOFF_DIR': str(tmp_path / 'op-backoff'),
        'TMP': str(tmp_path),
    }


def _sh(script: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ['sh', '-c', f'. "{LIBRARY}"; {script}'],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def _slept(env: dict[str, str]) -> list[str]:
    log = Path(env['TMP']) / 'slept'
    return log.read_text().split() if log.exists() else []


def _exits(env: dict[str, str], member: str, count: int) -> None:
    for _ in range(count):
        done = _sh(f'member_finish {member} 1', env)
        assert done.returncode == 0, done.stderr


@pytest.mark.parametrize(
    ('exits', 'pause'),
    [
        (0, None),
        (1, None),
        (2, None),
        (3, '5'),
        (4, '10'),
        (5, '20'),
        (6, '40'),
        (7, '60'),
        (12, '60'),
    ],
)
def test_the_wait_grows_with_the_exits_of_the_last_minute(
    sandbox: dict[str, str], exits: int, pause: str | None
) -> None:
    _exits(sandbox, 'worker', exits)
    done = _sh('member_backoff_wait worker', sandbox)
    assert done.returncode == 0, done.stderr
    assert _slept(sandbox) == ([] if pause is None else [pause])
    if pause is not None:
        assert f'{exits} exits in the last 60s' in done.stderr


def test_exits_older_than_the_window_do_not_count(sandbox: dict[str, str]) -> None:
    record = Path(sandbox['BACKOFF_DIR']) / 'beat'
    record.parent.mkdir()
    old = int(time.time()) - 600
    record.write_text(f'{old}\n{old + 1}\n{old + 2}\n{old + 3}\n')
    assert _sh('member_backoff_wait beat', sandbox).returncode == 0
    assert _slept(sandbox) == []


def test_finish_drops_the_old_entries_so_the_record_stays_small(sandbox: dict[str, str]) -> None:
    record = Path(sandbox['BACKOFF_DIR']) / 'beat'
    record.parent.mkdir()
    old = int(time.time()) - 600
    record.write_text('\n'.join(str(old + i) for i in range(50)) + '\n')
    _exits(sandbox, 'beat', 2)
    assert len(record.read_text().split()) == 2


def test_each_member_has_its_own_record(sandbox: dict[str, str]) -> None:
    _exits(sandbox, 'worker', 5)
    assert _sh('member_backoff_wait front', sandbox).returncode == 0
    assert _slept(sandbox) == []


def test_finish_says_what_the_exit_was_and_does_not_fail(sandbox: dict[str, str]) -> None:
    done = _sh('member_finish beat 3', sandbox)
    assert done.returncode == 0
    assert 'beat: exited with code 3' in done.stderr


def test_the_metrics_folder_of_a_member_starts_empty_on_every_start(
    sandbox: dict[str, str], tmp_path: Path
) -> None:
    stale = tmp_path / 'prom' / 'worker'
    stale.mkdir(parents=True)
    (stale / 'counter_123.db').write_text('dead process')
    done = _sh(
        'member_metrics_dir worker; echo "$PROMETHEUS_MULTIPROC_DIR"',
        {
            **sandbox,
            'METRICS_ROOT': str(tmp_path / 'prom'),
        },
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == str(stale)
    assert list(stale.iterdir()) == []


def test_the_python_apis_temporary_files_are_on_the_state_volume_and_start_empty(
    sandbox: dict[str, str], tmp_path: Path
) -> None:
    """/tmp of the combined container is memory under its limit, and a dataset archive of 2 GiB is spooled whole."""
    stale = tmp_path / 'disk' / 'api-py'
    stale.mkdir(parents=True)
    (stale / 'left').write_text('dead process')
    done = _sh(
        'member_disk_tmp api-py; echo "$TMPDIR"',
        {**sandbox, 'DISK_TMP_ROOT': str(tmp_path / 'disk')},
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == str(stale)
    assert list(stale.iterdir()) == []
    assert re.search(r'^member_disk_tmp api-py$', run_text('api-py'), re.M)
    assert '- openprocessor-state:/var/lib/openprocessor' in HOME.read_text()
