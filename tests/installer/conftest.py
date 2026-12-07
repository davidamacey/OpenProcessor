"""Fixtures for the installer tests; the harness lives in installer_harness.py."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from installer_harness import PROJECT, RELEASE, REPO_ROOT, Shimmed, build_fake_release, run_bash


if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(scope='session')
def fake_release(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_fake_release(tmp_path_factory.mktemp('release'))


@pytest.fixture(scope='session')
def installed(fake_release: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The root of one real install (written, nothing started) made by the installer, once per session.

    The installer is not what these tests examine, and running it takes seconds per test (a test that
    reads one line of ``--help`` waited 13 to 22 s on it under load). Nothing in the install or the shim's
    state names the directory it was made in, so each test starts from a copy.
    """
    shimmed = Shimmed(root=tmp_path_factory.mktemp('installed'), release=fake_release)
    shimmed.flag('allow_mutations')
    result = shimmed.run(
        [
            '--unattended',
            '--no-start',
            '--dir',
            'inst',
            '--project',
            PROJECT,
            '--version',
            RELEASE,
            '--tiers',
            'core',
        ]
    )
    assert result.returncode == 0, result.stderr
    (shimmed.state / 'allow_mutations').unlink()
    (shimmed.state / 'mutations.log').unlink(missing_ok=True)
    shimmed.log.write_text('')
    return shimmed.root


@pytest.fixture
def shimmed(tmp_path: Path, fake_release: Path) -> Shimmed:
    return Shimmed(root=tmp_path, release=fake_release)


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def bash():
    return run_bash
