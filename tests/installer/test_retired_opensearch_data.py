"""The search service variables are retired: a .env that still sets one stops the installer and the CLI.

Chapter 4 stage 3: the product runs no search service, so a leftover value would look like a working
setting that does nothing (``OP_OPENSEARCH_DATA`` also named a data directory that is no longer read).
"""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

import pytest
from _setup_dry_run_helpers import configure, dry


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

RETIRED = (
    'OP_OPENSEARCH_DATA',
    'OPENSEARCH_URL',
    'OPENSEARCH_INDEX',
    'OPENSEARCH_TIMEOUT',
    'OPENSEARCH_HEAP',
    'OPENSEARCH_PORT',
    'OPENSEARCH_IMAGE',
    'OPENSEARCH_DASHBOARDS_PORT',
    'OPENSEARCH_DASHBOARDS_IMAGE',
)


def _install(shimmed: Shimmed, name: str | None) -> Path:
    assert configure(shimmed).returncode == 0
    inst = (shimmed.root / 'inst').resolve()
    if name is not None:
        with (inst / '.env').open('a') as fh:
            fh.write(f'{name}=/srv/opensearch-data\n')
    return inst


def _cli(shimmed: Shimmed, inst: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(inst / 'openprocessor'), 'status'],
        check=False,
        cwd=str(shimmed.root),
        env=shimmed.env(),
        capture_output=True,
        text=True,
        timeout=60,
        start_new_session=True,
    )


@pytest.mark.parametrize('name', RETIRED)
def test_the_cli_refuses_a_retired_search_variable(shimmed: Shimmed, name: str) -> None:
    done = _cli(shimmed, _install(shimmed, name))
    assert done.returncode == 2, done.stderr
    assert f'{name} was removed' in done.stderr


@pytest.mark.parametrize('name', RETIRED)
def test_the_installer_refuses_it_too(shimmed: Shimmed, name: str) -> None:
    _install(shimmed, name)
    done = dry(shimmed)
    assert done.returncode == 2, done.stderr
    assert f'{name} was removed' in done.stderr


def test_without_the_key_nothing_is_refused(shimmed: Shimmed) -> None:
    inst = _install(shimmed, None)
    assert 'was removed' not in _cli(shimmed, inst).stderr
