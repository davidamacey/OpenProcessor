"""Concurrent writers of one file never raise.

Writers are independent spawned processes (no shared lock): with a fixed temp name the second
``replace()`` finds the file gone and raises ``FileNotFoundError``.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from src.utils.atomic_write import atomic_write_json


if TYPE_CHECKING:
    from collections.abc import Callable


PROCS = 4
WRITES = 1000
JOIN_DEADLINE_S = 120.0


def _hammer(target: str, n: int, queue: mp.Queue) -> None:
    errors = 0
    for i in range(n):
        try:
            atomic_write_json(Path(target), {'status': 'running', 'i': i, 'pid': os.getpid()})
        except FileNotFoundError:
            errors += 1
    queue.put(errors)


def _sleeper(_target: str, _n: int, _queue: mp.Queue) -> None:
    time.sleep(3600)


def _run(
    target: Path,
    procs: int,
    *,
    deadline_s: float = JOIN_DEADLINE_S,
    child: Callable[[str, int, mp.Queue], None] = _hammer,
) -> list[int]:
    ctx = mp.get_context('spawn')
    queue = ctx.Queue()
    workers = [ctx.Process(target=child, args=(str(target), WRITES, queue)) for _ in range(procs)]
    for w in workers:
        w.start()
    deadline = time.monotonic() + deadline_s
    for w in workers:
        w.join(timeout=max(0.0, deadline - time.monotonic()))
    stuck = [w.pid for w in workers if w.is_alive()]
    for w in workers:
        if w.is_alive():
            w.kill()
            w.join()
    assert not stuck, f'writers {stuck} did not exit within {deadline_s} s'
    assert [w.exitcode for w in workers] == [0] * procs
    return [queue.get(timeout=5) for _ in workers]


# Spawned processes write one file in turn: 103 s at 16 workers on a host at load 90, too near the unit default.
@pytest.mark.timeout(400)
def test_concurrent_writers_raise_nothing(tmp_path: Path) -> None:
    target = tmp_path / 'job' / 'state.json'
    target.parent.mkdir()
    assert _run(target, PROCS) == [0] * PROCS
    assert json.loads(target.read_text())['status'] == 'running'
    assert [p.name for p in target.parent.iterdir()] == ['state.json']


def test_control_single_writer_round_trips(tmp_path: Path) -> None:
    target = tmp_path / 'job' / 'state.json'
    target.parent.mkdir()
    assert _run(target, 1) == [0]
    assert json.loads(target.read_text())['i'] == WRITES - 1


def test_atomic_write_json_leaves_no_temp_file_on_failure(tmp_path: Path) -> None:
    target = tmp_path / 'x.json'
    atomic_write_json(target, {'a': 1})
    with pytest.raises(TypeError):
        atomic_write_json(target, {'a': object()}, default=None)
    assert target.read_text() == '{"a": 1}'
    assert [p.name for p in tmp_path.iterdir()] == ['x.json']


def test_a_writer_that_outlives_its_deadline_fails_the_run_and_is_killed(tmp_path: Path) -> None:
    target = tmp_path / 'job' / 'state.json'
    target.parent.mkdir()
    with pytest.raises(AssertionError, match=r'did not exit within 2\.0 s'):
        _run(target, 1, deadline_s=2.0, child=_sleeper)
