"""The round's preflight and a host that is already busy: a round started on a loaded host fails tests with time
limits and not the product, so it is refused at its start (audit 28 Dec 2026, L1); so is one on a host with too little
memory for the test databases, which are in memory."""

from __future__ import annotations

import os
import re
import subprocess
from typing import TYPE_CHECKING, Any

import pytest

from tests.scripts.test_round_real import REPO, Round, rnd


if TYPE_CHECKING:
    from pathlib import Path

__all__ = ['rnd']  # the fixture, used by name
pytestmark = pytest.mark.timeout(900)
CORES = os.cpu_count() or 1


def _load(tmp_path: Path, one_minute: float) -> str:
    path = tmp_path / 'loadavg'
    path.write_text(f'{one_minute:.2f} 1.00 1.00 1/100 1\n')
    return str(path)


def test_a_loaded_host_is_refused_with_the_load_the_cores_and_the_flag(
    rnd: Round, tmp_path: Path
) -> None:
    load = CORES + 3.5
    done = rnd.run(
        '--preflight', '--only', 'py-image', PREFLIGHT_LOADAVG_FILE=_load(tmp_path, load)
    )
    assert done.returncode == 3, done.stdout + done.stderr
    assert f'{load:.2f}' in done.stderr
    assert f'{CORES} cores' in done.stderr
    assert '--loaded-host' in done.stderr


def test_the_flag_starts_a_round_on_a_loaded_host(rnd: Round, tmp_path: Path) -> None:
    done = rnd.run(
        '--preflight', '--only', 'py-image', '--loaded-host',
        PREFLIGHT_LOADAVG_FILE=_load(tmp_path, CORES * 3),
    )  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize(('above', 'code'), [(0.0, 0), (0.5, 3)])
def test_a_round_needs_a_sixth_of_the_cores_idle(
    rnd: Round, tmp_path: Path, above: float, code: int
) -> None:
    done = rnd.run(
        '--preflight', '--only', 'py-image',
        PREFLIGHT_LOADAVG_FILE=_load(tmp_path, max(1, CORES * 5 // 6) + above),
    )  # fmt: skip
    assert done.returncode == code, done.stdout + done.stderr


def test_the_load_limit_can_be_set(rnd: Round, tmp_path: Path) -> None:
    done = rnd.run(
        '--preflight', '--only', 'py-image',
        PREFLIGHT_LOADAVG_FILE=_load(tmp_path, 3), ROUND_MAX_LOAD='2',
    )  # fmt: skip
    assert done.returncode == 3, done.stdout + done.stderr
    assert 'more than 2' in done.stderr


@pytest.mark.parametrize(
    'name',
    ['ROUND_MAX_LOAD', 'ROUND_MIN_FREE_GB', 'ROUND_MIN_FREE_ROOT_GB', 'ROUND_MIN_FREE_MEMORY_GB'],
)
def test_a_limit_that_is_not_a_number_is_refused(rnd: Round, name: str) -> None:
    env: dict[str, Any] = {name: 'lots'}
    done = rnd.run('--preflight', '--only', 'py-image', **env)
    assert done.returncode == 3, done.stdout + done.stderr
    assert f"{name} is 'lots', not a number" in done.stderr


def test_too_little_memory_is_refused_with_both_numbers(rnd: Round) -> None:
    done = rnd.run('--preflight', '--only', 'py-image', ROUND_MIN_FREE_MEMORY_GB='99999')
    assert done.returncode == 3, done.stdout + done.stderr
    assert re.search(r'\d+ GB of memory available, the round needs 99999 GB', done.stderr)


@pytest.mark.parametrize(('phase', 'fails'), [('4', '0'), ('1', '1')])
def test_judging_a_finished_round_is_not_held_back_by_the_load(
    tmp_path: Path, phase: str, fails: str
) -> None:
    script = (
        f'PHASE={phase}; LOADED_HOST=0; source scripts/test/lib/round_preflight.sh; '
        'pf_load 2>/dev/null; echo "$PREFLIGHT_FAILS"'
    )
    done = subprocess.run(
        ['bash', '-c', script],
        cwd=REPO,
        env={'PATH': '/usr/bin:/bin', 'PREFLIGHT_LOADAVG_FILE': _load(tmp_path, CORES * 3)},
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert done.stdout.strip() == fails


def test_a_host_whose_awk_fails_is_not_read_as_a_quiet_one(rnd: Round, tmp_path: Path) -> None:
    awk = rnd.bin / 'awk'
    awk.write_text('#!/bin/sh\necho "awk: fatal" >&2\nexit 2\n')
    awk.chmod(0o755)
    script = (
        'PHASE=1; LOADED_HOST=0; source scripts/test/lib/round_preflight.sh; pf_load; '
        'echo "$PREFLIGHT_FAILS"'
    )
    done = subprocess.run(
        ['bash', '-c', script],
        cwd=REPO,
        env={
            'PATH': f'{rnd.bin}:/usr/bin:/bin',
            'PREFLIGHT_LOADAVG_FILE': _load(tmp_path, CORES * 3),
        },
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert done.stdout.strip() == '1'
    assert 'cannot be compared' in done.stderr
