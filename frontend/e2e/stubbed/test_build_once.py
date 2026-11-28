"""`npm run build` runs once per session, however many xdist workers share it.

Every worker's `app_url` fixture builds the app. `npm run build` rewrites `.svelte-kit/` and
`build/` in place, so unguarded workers clobbered each other's files (`ENOENT copyfile`, over a
thousand setup errors at `-n 8`). `build_once` (e2e/harness/server.py) serialises them behind a
lock file: the first builds, the rest wait and reuse it.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import pytest
from harness.server import build_once


if TYPE_CHECKING:
    from pathlib import Path


WORKERS = 8


def _run_workers(shared: Path, build) -> list[BaseException | None]:
    def worker() -> BaseException | None:
        try:
            build_once(shared, build)
        except RuntimeError as exc:
            return exc
        return None

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        return [f.result() for f in [pool.submit(worker) for _ in range(WORKERS)]]


def test_concurrent_workers_build_exactly_once(tmp_path: Path) -> None:
    runs: list[float] = []
    active: list[int] = []
    overlaps: list[int] = []

    def build() -> None:
        active.append(1)
        overlaps.append(len(active))
        runs.append(time.monotonic())
        time.sleep(0.3)
        active.pop()

    assert _run_workers(tmp_path, build) == [None] * WORKERS
    assert len(runs) == 1
    assert max(overlaps) == 1


def test_a_failed_build_fails_every_worker_without_rebuilding(tmp_path: Path) -> None:
    runs: list[int] = []

    def build() -> None:
        runs.append(1)
        time.sleep(0.2)
        raise RuntimeError('npm run build failed: no space left')

    results = _run_workers(tmp_path, build)
    assert len(runs) == 1
    assert [str(r) for r in results] == ['npm run build failed: no space left'] * WORKERS


def test_a_separate_session_folder_builds_again(tmp_path: Path) -> None:
    runs: list[int] = []
    first, second = tmp_path / 'one', tmp_path / 'two'
    first.mkdir()
    second.mkdir()
    for folder in (first, second):
        build_once(folder, lambda: runs.append(1))
    assert len(runs) == 2


@pytest.mark.parametrize('result', ['', 'garbage'])
def test_an_unreadable_marker_is_not_taken_for_success(tmp_path: Path, result: str) -> None:
    (tmp_path / 'app-build.result').write_text(result)
    with pytest.raises(RuntimeError):
        build_once(tmp_path, lambda: None)
