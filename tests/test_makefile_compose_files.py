"""The Makefile takes its compose file list from ``compose_file_args``, the list the CLI and the installer use.

Before, the Makefile wrote its own ``-f`` list and left out the overlays ``.env`` switches on, so ``make up``
recreated ``api`` without the quarantine mount and ``backup-worker`` without the NAS mount."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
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
    assert line.startswith('docker compose  --env-file .env -f ./docker-compose.yml ')
    assert 'deploy/compose' not in line


def test_up_reads_the_installers_managed_env_before_env_so_a_person_value_wins(
    tmp_path: Path,
) -> None:
    root = make_tree(tmp_path)
    (root / '.install').mkdir()
    (root / '.install' / 'managed.env').write_text('API_WORKERS=3\n')
    line = _up_line(dry_run(root, 'up'))
    assert line.startswith('docker compose --env-file .install/managed.env --env-file .env -f ')


def test_up_adds_the_quarantine_overlay_when_env_switches_it_on(tmp_path: Path) -> None:
    line = _up_line(dry_run(make_tree(tmp_path, 'OP_QUARANTINE_OVERLAY=true\n'), 'up'))
    assert '-f ./deploy/compose/docker-compose.quarantine.yml' in line


def test_up_adds_the_nas_backup_overlay_when_env_names_the_folder(tmp_path: Path) -> None:
    line = _up_line(dry_run(make_tree(tmp_path, 'OP_BACKUP_NAS_DIR=/srv/backup-share/op\n'), 'up'))
    assert '-f ./deploy/compose/docker-compose.backup-nas.yml' in line


@pytest.mark.parametrize(
    ('variable', 'value', 'overlay'),
    [
        ('OP_DATA_DIR', '/srv/x', 'data-dir'),
        ('OP_QUARANTINE_OVERLAY', 'true', 'quarantine'),
        ('OP_BACKUP_NAS_DIR', '/srv/backup-share/op', 'backup-nas'),
    ],
)
def test_a_switch_in_the_shell_environment_works_like_one_in_env(
    tmp_path: Path, variable: str, value: str, overlay: str
) -> None:
    """`OP_DATA_DIR=/x make up` worked before the list came from compose_file_args: Compose reads the
    process environment before .env (https://docs.docker.com/compose/how-tos/environment-variables/envvars-precedence/)."""
    line = _up_line(dry_run(make_tree(tmp_path), 'up', env={variable: value}))
    assert f'-f ./deploy/compose/docker-compose.{overlay}.yml' in line


def test_the_dev_targets_keep_the_users_local_override_last(tmp_path: Path) -> None:
    make_tree(tmp_path)
    (tmp_path / 'docker-compose.local.yml').write_text('services: {}\n')
    out = dry_run(tmp_path, 'dev-down')
    files = re.findall(r' -f (\S+)', next(ln for ln in out.splitlines() if ln.endswith(' down')))
    assert files[-1] == './docker-compose.local.yml'
    assert 'deploy/compose/docker-compose.gpu-arbiter.yml' in files
