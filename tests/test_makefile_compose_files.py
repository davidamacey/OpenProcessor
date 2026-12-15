"""The Makefile takes its compose file list from ``compose_file_args``, the list the CLI and the installer use.

Before, the Makefile wrote its own ``-f`` list and left out the overlays ``.env`` switches on, so ``make up``
recreated ``api`` without the quarantine mount and ``backup-worker`` without the NAS mount."""

from __future__ import annotations

from typing import TYPE_CHECKING

from _make_tree import dry_run, make_tree


if TYPE_CHECKING:
    from pathlib import Path


def _up_line(out: str) -> str:
    (line,) = [ln for ln in out.splitlines() if ln.startswith('docker compose') and ' up -d' in ln]
    return line


def test_up_lists_only_the_base_file_for_an_install_with_nothing_switched_on(
    tmp_path: Path,
) -> None:
    line = _up_line(dry_run(make_tree(tmp_path), 'up'))
    assert line.startswith('docker compose -f ./docker-compose.yml ')
    assert 'deploy/compose' not in line


def test_up_adds_the_quarantine_overlay_when_env_switches_it_on(tmp_path: Path) -> None:
    line = _up_line(dry_run(make_tree(tmp_path, 'OP_QUARANTINE_OVERLAY=true\n'), 'up'))
    assert '-f ./deploy/compose/docker-compose.quarantine.yml' in line


def test_up_adds_the_nas_backup_overlay_when_env_names_the_folder(tmp_path: Path) -> None:
    line = _up_line(dry_run(make_tree(tmp_path, 'OP_BACKUP_NAS_DIR=/srv/backup-share/op\n'), 'up'))
    assert '-f ./deploy/compose/docker-compose.backup-nas.yml' in line
