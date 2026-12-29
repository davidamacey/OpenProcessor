"""Only the base compose file sits at the repository root; the ten overlays sit in `deploy/compose/`.

A guard that globs `docker-compose*.yml` at the root would, after the overlays moved, check the base
file alone and stay green, so every guard walks `compose_files()` and this test pins what that finds."""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

from tests.compose._helpers import REPO_ROOT, compose_files, stray_root_overlays


if TYPE_CHECKING:
    from pathlib import Path


OVERLAYS = {
    'backup-nas', 'data-dir', 'dev', 'docs', 'engine-only', 'engine-published', 'gpu-arbiter',
    'home-dev', 'home', 'pgbouncer', 'quarantine',
}  # fmt: skip


def test_compose_files_lists_the_base_and_every_overlay() -> None:
    found = compose_files()
    assert found[0] == REPO_ROOT / 'docker-compose.yml'
    assert {p.name for p in found[1:]} == {f'docker-compose.{n}.yml' for n in OVERLAYS}
    assert len(found) == 1 + len(OVERLAYS)
    assert all(p.is_file() for p in found)


def test_the_base_file_is_the_only_tracked_compose_file_at_the_root() -> None:
    done = subprocess.run(
        ['git', 'ls-files', 'docker-compose*.yml'],
        cwd=REPO_ROOT, check=True, capture_output=True, text=True, timeout=30,
    )  # fmt: skip
    assert done.stdout.split() == ['docker-compose.yml']


def test_no_overlay_sits_at_the_root() -> None:
    assert stray_root_overlays() == []


def test_an_overlay_planted_at_the_root_is_reported(tmp_path: Path) -> None:
    (tmp_path / 'docker-compose.yml').write_text('services: {}\n')
    (tmp_path / 'docker-compose.local.yml').write_text('services: {}\n')
    assert stray_root_overlays(tmp_path) == []
    (tmp_path / 'docker-compose.stray.yml').write_text('services: {}\n')
    assert [p.name for p in stray_root_overlays(tmp_path)] == ['docker-compose.stray.yml']
