"""Fixtures for the installer tests; the harness lives in installer_harness.py."""

from __future__ import annotations

import fcntl
import os
from typing import TYPE_CHECKING

import pytest
from installer_harness import REPO_ROOT, Shimmed, build_fake_release, run_bash
from installer_snapshots import restore as restore_snapshot


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from installer_snapshots import Restore


@pytest.fixture(scope='session')
def fake_release(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The fake release, built once for the whole run, not once per xdist worker.

    Under xdist the workers share the parent of their base temp directory (unique per run); the first to take the lock builds,
    the others find the sentinel and reuse it (pytest-xdist docs, "Making session-scoped fixtures
    execute only once"). The release is read-only to the tests, so sharing it changes nothing they prove.
    """
    if 'PYTEST_XDIST_WORKER' not in os.environ:
        return build_fake_release(tmp_path_factory.mktemp('release'))
    shared = tmp_path_factory.getbasetemp().parent / 'installer_fake_release'
    shared.mkdir(exist_ok=True)
    with (shared / 'build.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        release = shared / 'release'
        if not (shared / 'built').exists():
            build_fake_release(shared)
            (shared / 'built').touch()
        return release


@pytest.fixture(scope='session')
def snapshot_store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The folder the installed-directory snapshots of this run are kept in, one for all xdist workers.

    Same sharing rule as ``fake_release``: the workers share the parent of their base temp directory,
    which is unique per run; a run without xdist uses a folder of its own (its base temp's parent holds
    the earlier runs too).
    """
    if 'PYTEST_XDIST_WORKER' not in os.environ:
        return tmp_path_factory.mktemp('installer_snapshots')
    shared = tmp_path_factory.getbasetemp().parent / 'installer_snapshots'
    shared.mkdir(exist_ok=True)
    return shared


@pytest.fixture
def restore(snapshot_store: Path) -> Restore:
    """``restore(key, shimmed)``: make this test's host the one a build recipe of ``installer_snapshots.BUILDS``
    left (built once per run, copied here); returns its install folder. Call it first, before the test
    changes anything on ``shimmed``."""

    def run(key: str, shimmed: Shimmed) -> Path:
        return restore_snapshot(key, shimmed, snapshot_store)

    return run


def _snapshot(release: Path) -> dict[Path, tuple[int, int]]:
    return {
        p: (st.st_size, st.st_mtime_ns)
        for p in release.rglob('*')
        if p.is_file()
        for st in [p.stat()]
    }


@pytest.fixture
def shimmed(tmp_path: Path, fake_release: Path) -> Iterator[Shimmed]:
    """A shimmed host on the shared fake release. A test that changes release files copies the release
    first (``shimmed.release`` is then the copy); one that edits the shared tree in place would break the
    checksums every later test on any worker reads, so it fails here, by name."""
    before = _snapshot(fake_release)
    yield Shimmed(root=tmp_path, release=fake_release)
    after = _snapshot(fake_release)
    changed = sorted(
        str(p.relative_to(fake_release))
        for p in before.keys() | after.keys()
        if before.get(p) != after.get(p)
    )
    assert not changed, f'the test changed the shared fake release; copy it first: {changed}'


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def bash():
    return run_bash
