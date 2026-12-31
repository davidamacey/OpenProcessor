"""A round that is stopped leaves nothing big behind, and one that was killed is cleaned up by the next round."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import time
from typing import TYPE_CHECKING

import pytest

from tests.scripts.test_round_real import Round, rnd


if TYPE_CHECKING:
    from pathlib import Path

__all__ = ['rnd']  # the fixture, used by name
pytestmark = pytest.mark.timeout(600)


def _start(rnd: Round, env: dict[str, str] | None = None) -> subprocess.Popen[str]:
    """A round whose test step hangs, with what a long round has written by then."""
    proc = subprocess.Popen(
        rnd.command('--only', 'py-live'),
        env=env or rnd.env(FAKE_MODE='sleep'),
        stdout=(rnd.root.parent / 'round.out').open(
            'w'
        ),  # not a pipe: a killed round's tracks hold it open
        stderr=subprocess.STDOUT,
        text=True,
    )
    deadline = time.monotonic() + 300
    while not rnd.started.exists():
        assert proc.poll() is None, (rnd.root.parent / 'round.out').read_text()
        assert time.monotonic() < deadline, 'the test step never started'
        time.sleep(0.2)
    (rnd.out / 'archives' / 'cpu.tar.zst').write_text('x')
    (rnd.out / '.built' / 'archive-cpu').touch()
    (rnd.out / 'tmp' / 'nextest').mkdir(parents=True)
    (rnd.out / 'inst' / 'fresh').mkdir()
    (rnd.out / 'inst' / 'fresh' / 'data').write_text('x')
    (_temp(rnd, proc.pid) / 'pytest-of-me').mkdir()
    return proc


def _temp(rnd: Round, pid: int) -> Path:
    return rnd.root / '.claude' / 'tmp' / f'r{pid}'


def _leftovers(out: Path, temp: Path) -> list[str]:
    big = (out / 'archives', out / 'tmp', out / 'inst' / 'fresh', out / '.built' / 'archive-cpu')
    return [str(path) for path in (*big, out / '.running', temp) if path.exists()]


@pytest.mark.parametrize('sent', [signal.SIGTERM, signal.SIGINT])
def test_a_stopped_round_removes_its_folders_and_temp_files(rnd: Round, sent: int) -> None:
    proc = _start(rnd)
    try:
        proc.send_signal(sent)
        proc.wait(timeout=300)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 128 + sent
    assert _leftovers(rnd.out, _temp(rnd, proc.pid)) == []
    assert (rnd.out / 'head.txt').is_file(), 'the record of the round stays'


@pytest.mark.parametrize('sent', [signal.SIGTERM, signal.SIGINT])
def test_more_signals_during_the_cleanup_do_not_cut_it_short(rnd: Round, sent: int) -> None:
    proc = _start(rnd)
    deadline = time.monotonic() + 300
    try:
        while proc.poll() is None:
            assert time.monotonic() < deadline, 'the round never ended'
            proc.send_signal(sent)
            time.sleep(0.02)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 128 + sent
    assert _leftovers(rnd.out, _temp(rnd, proc.pid)) == []


def test_the_next_round_cleans_up_after_one_that_was_killed(rnd: Round) -> None:
    proc = _start(rnd)
    step = int(rnd.started.read_text())
    proc.kill()
    proc.wait(timeout=60)
    temp = _temp(rnd, proc.pid)
    assert len(_leftovers(rnd.out, temp)) == 6, 'a killed round cannot clean up'

    dead = rnd.out
    rnd.out = dead.with_name('next')
    calls = len(rnd.calls())
    done = rnd.run('--only', 'py-image')
    # the sandbox cannot build images, so the round is red; it did run to its end
    assert 'round finished' in done.stdout, done.stdout + done.stderr
    assert _leftovers(dead, temp) == []
    assert 'down -v --remove-orphans' in rnd.calls()[calls:], 'its stack is taken down'
    with pytest.raises(ProcessLookupError):
        os.kill(step, 0)


def test_the_load_sampler_ends_with_a_killed_round(rnd: Round) -> None:
    rnd_env = rnd.env(FAKE_MODE='sleep', ROUND_SAMPLE_SECONDS='1')
    proc = _start(rnd, rnd_env)
    load = rnd.out / 'load.tsv'
    proc.kill()
    proc.wait(timeout=60)
    time.sleep(3)
    lines = len(load.read_text().splitlines())
    time.sleep(3)
    try:
        assert lines > 1
        assert len(load.read_text().splitlines()) == lines, 'the sampler outlived its round'
    finally:
        rnd.out = rnd.out.with_name('next')
        rnd.run('--only', 'py-image')  # takes the killed round's step down


def test_a_round_that_still_runs_is_left_alone(rnd: Round) -> None:
    proc = _start(rnd)
    try:
        first, rnd.out = rnd.out, rnd.out.with_name('next')
        rnd.run('--only', 'py-image')
        assert len(_leftovers(first, _temp(rnd, proc.pid))) == 6
        assert proc.poll() is None
    finally:
        proc.terminate()
        proc.wait(timeout=300)


def test_a_finished_phase_keeps_what_the_next_phase_reads(rnd: Round) -> None:
    (rnd.out / 'archives').mkdir(parents=True)
    (rnd.out / 'archives' / 'cpu.tar.zst').write_text('x')
    done = rnd.run('--only', 'py-image', '--phase', '1')
    assert done.returncode == 0, done.stdout + done.stderr
    assert (rnd.out / 'archives' / 'cpu.tar.zst').is_file()
    assert not (rnd.out / '.running').exists()
    left = rnd.root / '.claude' / 'tmp'
    assert not list(left.glob('r*'))
    shutil.rmtree(left, ignore_errors=True)
