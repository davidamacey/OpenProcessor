"""A real round holds the host's lock from its start to the end of its process, so two heavy runs never share the host,
and the lock goes with the round however it ends."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import pytest

from tests.scripts.test_round_real import REPO, Round, rnd


__all__ = ['rnd']  # the fixture, used by name
pytestmark = pytest.mark.timeout(300)

HOLD = (
    'MAIN_ROOT=/srv/product; OUT=/srv/rounds/r9; PHASE=; '
    'source scripts/test/lib/round_preflight.sh; source scripts/test/lib/round_lock.sh; '
    'take_host_lock || exit 3; echo taken; read -r _'
)


def _host(home: Path) -> Path:
    folder = home / 'host-coord'
    folder.mkdir(parents=True)
    return folder / 'heavy.lock'


def _round(home: Path, **env: str) -> subprocess.Popen[str]:
    return subprocess.Popen(
        ['bash', '-c', HOLD],
        cwd=REPO,
        env={'PATH': '/usr/bin:/bin', 'HOME': str(home), **env},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _is_free(lock: Path) -> bool:
    return subprocess.run(['flock', '-n', str(lock), 'true'], check=False).returncode == 0


def _wait_free(lock: Path) -> bool:
    end = time.monotonic() + 20
    while time.monotonic() < end:
        if _is_free(lock):
            return True
        time.sleep(0.2)
    return False


@pytest.mark.parametrize('stop', ['end', 'terminate', 'kill'])
def test_the_lock_is_held_while_the_round_runs_and_goes_with_it(tmp_path: Path, stop: str) -> None:
    lock = _host(tmp_path)
    owner = Path(f'{lock}.owner')
    first = _round(tmp_path)
    assert first.stdout is not None
    assert first.stdin is not None
    try:
        assert first.stdout.readline() == 'taken\n'
        assert not _is_free(lock)
        assert owner.read_text().startswith('product: release round r9, since ')

        second = _round(tmp_path)
        out, err = second.communicate('\n', timeout=60)
        assert (second.returncode, out) == (3, '')
        assert 'product: release round r9' in err, 'the refusal names the holder'
    finally:
        if stop == 'end':
            first.stdin.write('\n')
            first.stdin.flush()
        else:
            getattr(first, stop)()
        first.wait(timeout=60)
    assert _wait_free(lock)
    assert owner.read_text() == ''


def test_a_shared_round_runs_beside_shared_runs_and_not_beside_an_exclusive_one(
    tmp_path: Path,
) -> None:
    lock = _host(tmp_path)
    first = _round(tmp_path, ROUND_HOST_LOCK='shared')
    assert first.stdout is not None
    try:
        assert first.stdout.readline() == 'taken\n'
        beside = _round(tmp_path, ROUND_HOST_LOCK='shared')
        assert beside.communicate('\n', timeout=60)[0] == 'taken\n'
        alone = _round(tmp_path)
        assert alone.communicate('\n', timeout=60)[0] == ''
        assert alone.returncode == 3
    finally:
        first.communicate('\n', timeout=60)
    assert _wait_free(lock)


def test_a_host_without_the_shared_folder_has_no_lock(tmp_path: Path) -> None:
    done = _round(tmp_path)
    out, err = done.communicate('\n', timeout=60)
    assert (done.returncode, out, err) == (0, 'taken\n', '')
    assert not (tmp_path / 'host-coord').exists()


def test_the_preflight_refuses_while_another_run_holds_the_host(rnd: Round) -> None:
    lock = _host(rnd.home)
    Path(f'{lock}.owner').write_text('other: a load test, since 12:00\n')
    with subprocess.Popen(
        ['flock', str(lock), 'bash', '-c', 'echo held; read -r _'],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as holder:
        assert holder.stdout is not None
        assert holder.stdout.readline() == 'held\n'
        done = rnd.run('--preflight', '--only', 'py-image')
        holder.communicate('\n', timeout=60)
    assert done.returncode == 3, done.stdout + done.stderr
    assert 'other: a load test, since 12:00' in done.stderr
    assert rnd.run('--preflight', '--only', 'py-image').returncode == 0
