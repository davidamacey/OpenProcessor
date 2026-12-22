"""A moved install directory: `setup-openprocessor.sh --adopt-moved-install` (INSTALLATION.md, "Moving an install").

`.install/state.json` pins the directory an install was made in, and the CLI and the installer refuse a
directory whose state names another one. A move (mv, rsync) therefore leaves an install nobody may touch.
Adopting verifies everything first and changes nothing when anything is unclear: the old directory no longer
holds an install, no container of the project runs or belongs to a third directory, every path in `.env` and
the generated overlays that names the old directory can be rewritten without doubt. Only then it saves the
originals, removes the project's stopped containers (they carry the old working directory), re-creates the
bind store volume whose device is the old data folder, and writes the new directory into state.json last.
Docs: https://docs.docker.com/reference/cli/docker/volume/inspect/ (a volume's driver options),
https://docs.docker.com/reference/compose-file/volumes/ (driver_opts of a bind volume).
"""

from __future__ import annotations

import json
import shutil
import stat
from typing import TYPE_CHECKING

import pytest
import test_cli_project
from installer_harness import PROJECT, RELEASE
from test_cli_project import cli


if TYPE_CHECKING:
    import subprocess
    from pathlib import Path

    from installer_harness import Shimmed

inst = test_cli_project.inst
FLAG = '--adopt-moved-install'
COLLISION = 3


def _moved(shimmed: Shimmed, inst: Path) -> tuple[Path, Path]:
    """The install moved to `moved/`; returns (old, new)."""
    new = shimmed.root / 'moved'
    shutil.move(str(inst), str(new))
    return inst, new.resolve()


def _env(new: Path, *lines: str) -> None:
    with (new / '.env').open('a') as fh:
        fh.write('\n' + '\n'.join(lines) + '\n')


def _adopt(shimmed: Shimmed, new: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    return shimmed.run([FLAG, '--dir', str(new), '--unattended', *extra])


def _recorded_dir(new: Path) -> str:
    return json.loads((new / '.install' / 'state.json').read_text())['install_dir']


def _snapshot(new: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(new)): p.read_bytes()
        for p in sorted(new.rglob('*'))
        if p.is_file()
        and 'install.log' not in p.name
        and p.name != 'lock'
        and not p.name.startswith('timings-')
    }


def _containers(shimmed: Shimmed, rows: str, *, stopped: str = '') -> None:
    (shimmed.state / 'containers.tsv').write_text(rows)
    if stopped:
        (shimmed.state / 'containers_stopped.tsv').write_text(stopped)


def test_a_plain_rerun_in_a_moved_install_names_the_move_and_the_way_out(
    shimmed: Shimmed, inst: Path
) -> None:
    old, new = _moved(shimmed, inst)
    before = _snapshot(new)
    done = shimmed.run(['--unattended', '--no-start', '--dir', str(new), '--version', RELEASE])
    assert done.returncode == COLLISION
    assert 'moved' in done.stderr
    assert FLAG in done.stderr
    assert str(old) in done.stderr
    assert _snapshot(new) == before


def test_the_cli_in_a_moved_install_points_at_the_way_out(shimmed: Shimmed, inst: Path) -> None:
    _old, new = _moved(shimmed, inst)
    done = cli(shimmed, new, 'status')
    assert done.returncode == 3
    assert FLAG in done.stdout + done.stderr


def test_adopting_rewrites_the_paths_under_the_old_directory_and_nothing_else(
    shimmed: Shimmed, inst: Path
) -> None:
    shimmed.flag('allow_mutations')
    old, new = _moved(shimmed, inst)
    _env(
        new,
        f'OP_BACKUP_DIR={old}/library-backup',
        f'OP_SOURCE_EXTRA_ROOTS=nas=/srv/photos,inside={old}/data/extra',
        'OP_DATA_DIR=/srv/elsewhere',
    )
    done = _adopt(shimmed, new)
    assert done.returncode == 0, done.stderr
    env = (new / '.env').read_text()
    assert f'OP_BACKUP_DIR={new}/library-backup' in env
    assert f'OP_SOURCE_EXTRA_ROOTS=nas=/srv/photos,inside={new}/data/extra' in env
    assert 'OP_DATA_DIR=/srv/elsewhere' in env
    assert str(old) not in env
    assert _recorded_dir(new) == str(new)
    assert stat.S_IMODE((new / '.env').stat().st_mode) == 0o600
    assert stat.S_IMODE((new / '.install' / 'state.json').stat().st_mode) == 0o600
    saved = list((new / '.install').glob('moved-from-*'))
    assert len(saved) == 1
    assert str(old) in (saved[0] / '.env').read_text()
    assert str(old) in (saved[0] / 'state.json').read_text()
    assert './openprocessor start' in done.stdout
    assert shimmed.mutating_docker_calls() == []


def test_adopting_makes_the_cli_work_again(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('allow_mutations')
    _old, new = _moved(shimmed, inst)
    assert _adopt(shimmed, new).returncode == 0
    done = cli(shimmed, new, 'stop')
    assert done.returncode == 0, done.stderr


def test_adopting_twice_changes_nothing_the_second_time(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('allow_mutations')
    _old, new = _moved(shimmed, inst)
    assert _adopt(shimmed, new).returncode == 0
    before = _snapshot(new)
    done = _adopt(shimmed, new)
    assert done.returncode == 0, done.stderr
    assert 'nothing to adopt' in done.stdout
    assert _snapshot(new) == before


def test_a_dry_run_prints_the_plan_and_writes_nothing(shimmed: Shimmed, inst: Path) -> None:
    old, new = _moved(shimmed, inst)
    _env(new, f'OP_BACKUP_DIR={old}/library-backup')
    before = _snapshot(new)
    done = _adopt(shimmed, new, '--dry-run')
    assert done.returncode == 0, done.stderr
    assert 'DRY' in done.stdout
    assert 'OP_BACKUP_DIR' in done.stdout
    assert _snapshot(new) == before
    assert shimmed.mutating_docker_calls() == []


def test_a_copy_is_refused_while_the_old_directory_still_holds_the_install(
    shimmed: Shimmed, inst: Path
) -> None:
    shimmed.flag('allow_mutations')
    new = shimmed.root / 'copy'
    shutil.copytree(inst, new, symlinks=True)
    before = _snapshot(new)
    done = _adopt(shimmed, new.resolve())
    assert done.returncode == COLLISION
    assert 'still holds an install' in done.stderr
    assert _snapshot(new) == before


def test_a_running_container_of_the_project_is_refused(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('allow_mutations')
    old, new = _moved(shimmed, inst)
    _containers(shimmed, f'{PROJECT}|{old}|{PROJECT}-api-1|\n')
    before = _snapshot(new)
    done = _adopt(shimmed, new)
    assert done.returncode == COLLISION
    assert 'running' in done.stderr
    assert _snapshot(new) == before
    assert shimmed.mutating_docker_calls() == []


def test_a_container_of_a_third_directory_is_refused(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('allow_mutations')
    _old, new = _moved(shimmed, inst)
    _containers(shimmed, '', stopped=f'{PROJECT}|/srv/other|{PROJECT}-api-1|\n')
    before = _snapshot(new)
    done = _adopt(shimmed, new)
    assert done.returncode == COLLISION
    assert '/srv/other' in done.stderr
    assert _snapshot(new) == before
    assert shimmed.mutating_docker_calls() == []


def test_docker_that_cannot_be_asked_refuses(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('allow_mutations')
    shimmed.flag('ps_fail')
    _old, new = _moved(shimmed, inst)
    before = _snapshot(new)
    done = _adopt(shimmed, new)
    assert done.returncode != 0
    assert 'cannot query Docker' in done.stderr
    assert _snapshot(new) == before


def test_stopped_containers_of_the_old_directory_are_removed_by_name(
    shimmed: Shimmed, inst: Path
) -> None:
    shimmed.flag('allow_mutations')
    old, new = _moved(shimmed, inst)
    _containers(
        shimmed,
        '',
        stopped=f'{PROJECT}|{old}|{PROJECT}-api-1|\n{PROJECT}|{old}|{PROJECT}-postgres-1|\n',
    )
    done = _adopt(shimmed, new)
    assert done.returncode == 0, done.stderr
    calls = shimmed.mutating_docker_calls()
    assert calls == [f'docker rm {PROJECT}-api-1 {PROJECT}-postgres-1']
    assert _recorded_dir(new) == str(new)


@pytest.mark.parametrize(
    ('line', 'key'),
    [
        ('OP_BACKUP_DIR={old}2/library-backup', 'OP_BACKUP_DIR'),
        ('OP_SOURCE_EXTRA_ROOTS=a=/x{old}y', 'OP_SOURCE_EXTRA_ROOTS'),
    ],
)
def test_a_value_that_holds_the_old_path_ambiguously_is_refused_by_name(
    shimmed: Shimmed, inst: Path, line: str, key: str
) -> None:
    shimmed.flag('allow_mutations')
    old, new = _moved(shimmed, inst)
    _env(new, line.format(old=old))
    before = _snapshot(new)
    done = _adopt(shimmed, new)
    assert done.returncode == COLLISION
    assert key in done.stderr
    assert _snapshot(new) == before
    assert shimmed.mutating_docker_calls() == []


def test_the_users_own_override_file_that_names_the_old_path_is_refused(
    shimmed: Shimmed, inst: Path
) -> None:
    shimmed.flag('allow_mutations')
    old, new = _moved(shimmed, inst)
    (new / 'docker-compose.local.yml').write_text(f'# mount {old}/extra\nservices: {{}}\n')
    before = _snapshot(new)
    done = _adopt(shimmed, new)
    assert done.returncode == COLLISION
    assert 'docker-compose.local.yml' in done.stderr
    assert _snapshot(new) == before


def test_a_generated_overlay_is_rewritten_with_the_env(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('allow_mutations')
    old, new = _moved(shimmed, inst)
    (new / 'docker-compose.source-roots.yml').write_text(
        f'services:\n  api:\n    volumes:\n      - {old}/data/extra:/data/extra:ro\n'
    )
    assert _adopt(shimmed, new).returncode == 0
    text = (new / 'docker-compose.source-roots.yml').read_text()
    assert f'- {new}/data/extra:/data/extra:ro' in text
    assert str(old) not in text


def test_the_bind_store_volume_of_the_old_data_folder_is_recreated(
    shimmed: Shimmed, inst: Path
) -> None:
    shimmed.flag('allow_mutations')
    old, new = _moved(shimmed, inst)
    _env(new, f'OP_DATA_DIR={old}/data')
    (new / 'data' / 'store').mkdir(parents=True)
    volume = f'{PROJECT}_openprocessor-store'
    (shimmed.state / 'volumes.txt').write_text(f'{volume}\n')
    (shimmed.state / 'volume_device').mkdir()
    (shimmed.state / 'volume_device' / volume).write_text(f'{old}/data/store\n')
    done = _adopt(shimmed, new)
    assert done.returncode == 0, done.stderr
    assert f'OP_DATA_DIR={new}/data' in (new / '.env').read_text()
    assert shimmed.mutating_docker_calls() == [f'docker volume rm {volume}']


def test_the_store_volume_is_not_touched_when_the_data_folder_did_not_move(
    shimmed: Shimmed, inst: Path
) -> None:
    shimmed.flag('allow_mutations')
    _old, new = _moved(shimmed, inst)
    _env(new, 'OP_DATA_DIR=/srv/elsewhere')
    volume = f'{PROJECT}_openprocessor-store'
    (shimmed.state / 'volumes.txt').write_text(f'{volume}\n')
    (shimmed.state / 'volume_device').mkdir()
    (shimmed.state / 'volume_device' / volume).write_text('/srv/elsewhere/store\n')
    assert _adopt(shimmed, new).returncode == 0
    assert shimmed.mutating_docker_calls() == []


def test_a_store_volume_with_an_unknown_device_is_refused(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('allow_mutations')
    _old, new = _moved(shimmed, inst)
    _env(new, 'OP_DATA_DIR=/srv/elsewhere')
    volume = f'{PROJECT}_openprocessor-store'
    (shimmed.state / 'volumes.txt').write_text(f'{volume}\n')
    (shimmed.state / 'volume_device').mkdir()
    (shimmed.state / 'volume_device' / volume).write_text('/srv/third/store\n')
    before = _snapshot(new)
    done = _adopt(shimmed, new)
    assert done.returncode == COLLISION
    assert '/srv/third/store' in done.stderr
    assert _snapshot(new) == before
    assert shimmed.mutating_docker_calls() == []


def test_the_data_folder_must_have_moved_with_the_install(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('allow_mutations')
    old, new = _moved(shimmed, inst)
    _env(new, f'OP_DATA_DIR={old}/data')
    volume = f'{PROJECT}_openprocessor-store'
    (shimmed.state / 'volumes.txt').write_text(f'{volume}\n')
    (shimmed.state / 'volume_device').mkdir()
    (shimmed.state / 'volume_device' / volume).write_text(f'{old}/data/store\n')
    before = _snapshot(new)
    done = _adopt(shimmed, new)
    assert done.returncode == COLLISION
    assert f'{new}/data/store' in done.stderr
    assert _snapshot(new) == before
    assert shimmed.mutating_docker_calls() == []


def test_a_project_mismatch_between_env_and_state_is_refused(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('allow_mutations')
    _old, new = _moved(shimmed, inst)
    test_cli_project.set_env_project(new, 'someone-else')
    before = _snapshot(new)
    done = _adopt(shimmed, new)
    assert done.returncode == COLLISION
    assert 'project mismatch' in done.stderr
    assert _snapshot(new) == before


def test_a_directory_that_is_not_an_install_is_refused(shimmed: Shimmed) -> None:
    shimmed.flag('allow_mutations')
    empty = shimmed.root / 'empty'
    empty.mkdir()
    done = _adopt(shimmed, empty.resolve())
    assert done.returncode == COLLISION
    assert 'not an installer-managed directory' in done.stderr


def test_an_install_that_was_not_moved_has_nothing_to_adopt(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('allow_mutations')
    before = _snapshot(inst)
    done = _adopt(shimmed, inst)
    assert done.returncode == 0, done.stderr
    assert 'nothing to adopt' in done.stdout
    assert _snapshot(inst) == before
