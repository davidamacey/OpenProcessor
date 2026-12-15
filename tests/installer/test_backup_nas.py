"""The NAS backup place (OP_BACKUP_NAS_DIR, deploy/compose/docker-compose.backup-nas.yml): it fails closed.

A share that is not mounted leaves an empty folder on the install's own disk; a repository made there fills
that disk and protects nothing. The start and `backup target add` therefore refuse unless the folder is on a
mount of its own. The compose files themselves are covered by test_compose_file_list.py.
Docs: https://man7.org/linux/man-pages/man8/findmnt.8.html (the mount of a path),
https://docs.docker.com/reference/compose-file/services/#volumes (create_host_path).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import test_cli_project
from installer_harness import REPO_ROOT, run_bash
from test_cli_backup import PY, cli_tty
from test_cli_project import cli


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

inst = test_cli_project.inst
LIB = REPO_ROOT / 'scripts' / 'lib' / 'backup_nas.sh'
OVERLAY = 'deploy/compose/docker-compose.backup-nas.yml'


def _mounts(shimmed: Shimmed, *pairs: tuple[Path | str, str]) -> None:
    """findmnt answers: each (path prefix, mount point) pair; the longest prefix wins."""
    (shimmed.state / 'findmnt_targets').write_text(''.join(f'{p} {m}\n' for p, m in pairs))


def _nas(shimmed: Shimmed, inst: Path, *, mounted: bool) -> Path:
    """A NAS folder; `mounted` puts it on a mount of its own, else on the install's disk."""
    nas = shimmed.root / 'nas'
    nas.mkdir()
    own = '/srv/share-mount' if mounted else '/'
    _mounts(shimmed, (shimmed.root, '/'), (nas, own))
    with (inst / '.env').open('a') as fh:
        fh.write(f'OP_BACKUP_NAS_DIR={nas}\n')
    return nas


def _require(shimmed: Shimmed, inst: Path, folder: str) -> tuple[int, str]:
    done = run_bash(
        f'source {REPO_ROOT}/scripts/lib/colors.sh; source {LIB}; backup_nas_require_mounted "{folder}" "{inst}"',
        env=shimmed.env(),
    )
    return done.returncode, done.stdout + done.stderr


def _up_lines(shimmed: Shimmed) -> list[str]:
    return [ln for ln in shimmed.mutating_docker_calls() if ln.endswith(' up -d --remove-orphans')]


def test_a_folder_on_its_own_mount_is_accepted(shimmed: Shimmed, inst: Path) -> None:
    nas = _nas(shimmed, inst, mounted=True)
    assert _require(shimmed, inst, str(nas))[0] == 0


def test_a_folder_on_the_installs_disk_is_refused(shimmed: Shimmed, inst: Path) -> None:
    nas = _nas(shimmed, inst, mounted=False)
    rc, out = _require(shimmed, inst, str(nas))
    assert rc == 1
    assert 'not mounted' in out


def test_a_missing_folder_a_relative_path_and_an_unknown_mount_are_refused(
    shimmed: Shimmed, inst: Path
) -> None:
    nas = _nas(shimmed, inst, mounted=True)
    assert _require(shimmed, inst, str(nas / 'absent'))[0] == 1
    assert _require(shimmed, inst, 'nas')[0] == 1
    (shimmed.state / 'findmnt_targets').unlink()
    rc, out = _require(shimmed, inst, str(nas))
    assert rc == 1
    assert 'cannot tell' in out


def test_start_refuses_while_the_share_is_not_mounted(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('allow_mutations')
    _nas(shimmed, inst, mounted=False)
    done = cli(shimmed, inst, 'start')
    assert done.returncode != 0
    assert 'not mounted' in done.stderr + done.stdout
    assert _up_lines(shimmed) == []


def test_start_with_the_share_mounted_uses_the_overlay(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('allow_mutations')
    _nas(shimmed, inst, mounted=True)
    done = cli(shimmed, inst, 'start')
    assert done.returncode == 0, done.stderr
    assert OVERLAY in _up_lines(shimmed)[0]


def test_start_without_the_setting_never_looks_at_mounts(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('allow_mutations')
    done = cli(shimmed, inst, 'start')
    assert done.returncode == 0, done.stderr
    assert OVERLAY not in _up_lines(shimmed)[0]


def test_adding_the_nas_place_without_the_setting_is_refused_before_anything_runs(
    shimmed: Shimmed, inst: Path
) -> None:
    shimmed.flag('allow_mutations')
    shimmed.flag('api_container')
    done = cli(
        shimmed, inst, 'backup', 'target', 'add', 'nas', '--repository', '/backup/nas/repository'
    )
    assert done.returncode == 2
    assert 'OP_BACKUP_NAS_DIR' in done.stderr + done.stdout
    assert PY not in shimmed.log.read_text()


def test_adding_the_nas_place_on_an_unmounted_share_is_refused_before_anything_runs(
    shimmed: Shimmed, inst: Path
) -> None:
    shimmed.flag('allow_mutations')
    shimmed.flag('api_container')
    _nas(shimmed, inst, mounted=False)
    rc, out, _ = cli_tty(
        shimmed,
        inst,
        ['backup', 'target', 'add', 'nas', '--repository', '/backup/nas/repository', '--create'],
        [(b'input hidden): ', '')],
    )
    assert rc != 0
    assert 'not mounted' in out
    assert PY not in shimmed.log.read_text()
    assert not (inst / 'secrets' / 'backup' / 'nas').exists()


def test_adding_the_nas_place_on_a_mounted_share_runs_the_server_half(
    shimmed: Shimmed, inst: Path
) -> None:
    shimmed.flag('allow_mutations')
    shimmed.flag('api_container')
    _nas(shimmed, inst, mounted=True)
    rc, out, _ = cli_tty(
        shimmed,
        inst,
        ['backup', 'target', 'add', 'nas', '--repository', '/backup/nas/repository', '--create'],
        [
            (b'input hidden): ', ''),
        ],
    )
    assert rc == 0, out
    assert (
        f'{PY} target add nas --repository /backup/nas/repository --create'
        in shimmed.log.read_text()
    )


@pytest.mark.parametrize('repository', ['/backup/local/repository', 's3:h/b', 'rest:https://h/r'])
def test_other_places_never_ask_for_the_nas_setting(
    shimmed: Shimmed, inst: Path, repository: str
) -> None:
    shimmed.flag('allow_mutations')
    done = cli(shimmed, inst, 'backup', 'target', 'add', 'x', '--repository', repository)
    assert 'OP_BACKUP_NAS_DIR' not in done.stderr + done.stdout
