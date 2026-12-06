"""One list of compose files for the CLI and the installer (scripts/lib/compose_files.sh).

The installer once ran `docker compose -f docker-compose.yml` alone, so the postgres it started for
the dump before an upgrade of a data-dir install sat on a new empty named volume and the dump failed.
Docs: https://docs.docker.com/compose/how-tos/multiple-compose-files/merge/ (files merge in order),
https://docs.docker.com/reference/cli/docker/compose/ (-f, --project-directory).
"""

from __future__ import annotations

import re
import subprocess
from typing import TYPE_CHECKING

import pytest
import test_cli_project
from installer_harness import SCRIPT
from test_cli_project import cli


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

inst = test_cli_project.inst

OVERLAYS = (
    'home',
    'home-data-dir',
    'data-dir',
    'backup-nas',
    'home-backup-nas',
    'triton-cards',
    'source-roots',
    'quarantine',
    'local',
)
# case name -> (.env lines, overlay files present, overlays expected after the base file, in order)
CASES = {
    'none': ([], (), []),
    'data-dir': (['OP_DATA_DIR=/srv/opdata'], ('data-dir',), ['data-dir']),
    # faces off changes OP_TRITON_PRELOAD (compose_triton_preload), never the file list
    'faces-off': (['OP_FACES_ENABLED=false'], (), []),
    'local': ([], ('local',), ['local']),
    'source-roots': ([], ('source-roots',), ['source-roots']),
    # the overlay is added only when the install switches it on, even if the file is shipped
    'quarantine-on': (['OP_QUARANTINE_OVERLAY=true'], ('quarantine',), ['quarantine']),
    'quarantine-off': (['OP_QUARANTINE_OVERLAY=false'], ('quarantine',), []),
    'quarantine-unset': ([], ('quarantine',), []),
    'quarantine-on-without-file': (['OP_QUARANTINE_OVERLAY=true'], (), []),
    # the home layout follows the footprint, never the file alone; its data-dir pair needs both
    'home-tiny': (['OP_FOOTPRINT=tiny'], ('home',), ['home']),
    'home-small': (['OP_FOOTPRINT=small'], ('home',), ['home']),
    'home-standard': (['OP_FOOTPRINT=standard'], ('home',), []),
    'home-unset': ([], ('home',), []),
    'home-without-file': (['OP_FOOTPRINT=tiny'], (), []),
    'home-data-dir': (
        ['OP_FOOTPRINT=tiny', 'OP_DATA_DIR=/srv/opdata'],
        ('home', 'home-data-dir', 'data-dir'),
        ['home', 'data-dir', 'home-data-dir'],
    ),
    'home-data-dir-standard': (
        ['OP_FOOTPRINT=standard', 'OP_DATA_DIR=/srv/opdata'],
        ('home', 'home-data-dir', 'data-dir'),
        ['data-dir'],
    ),
    # the NAS backup place is mounted only while OP_BACKUP_NAS_DIR names a folder; the home layout's merged
    # `worker` carries its own file
    'backup-nas': (
        ['OP_BACKUP_NAS_DIR=/srv/backup-share/op'],
        ('backup-nas', 'home-backup-nas'),
        ['backup-nas'],
    ),
    'backup-nas-unset': ([], ('backup-nas', 'home-backup-nas'), []),
    'backup-nas-without-file': (['OP_BACKUP_NAS_DIR=/srv/backup-share/op'], (), []),
    'home-backup-nas': (
        ['OP_FOOTPRINT=tiny', 'OP_BACKUP_NAS_DIR=/srv/backup-share/op'],
        ('home', 'backup-nas', 'home-backup-nas'),
        ['home', 'backup-nas', 'home-backup-nas'],
    ),
    'everything': (
        ['OP_DATA_DIR=/srv/opdata', 'OP_FACES_ENABLED=off', 'OP_QUARANTINE_OVERLAY=on'],
        ('data-dir', 'triton-cards', 'source-roots', 'quarantine', 'local'),
        ['data-dir', 'triton-cards', 'source-roots', 'quarantine', 'local'],
    ),
}


def _files(line: str) -> list[str]:
    return re.findall(r' -f (\S+)', line)


def _prepare(inst: Path, env_lines: list[str], present: tuple[str, ...]) -> None:
    for name in OVERLAYS:
        (inst / f'docker-compose.{name}.yml').unlink(missing_ok=True)
    for name in present:
        (inst / f'docker-compose.{name}.yml').write_text('services: {}\n')
    with (inst / '.env').open('a') as fh:
        fh.write('\n' + '\n'.join(env_lines) + '\n')


def _installer_files(shimmed: Shimmed, inst: Path) -> list[str]:
    """The -f list the installer's dc() passes to compose for this install. The harness pins
    ``OP_FOOTPRINT=standard`` in the shell, which Compose's order puts before ``.env``; the footprint
    of a case comes from its ``.env`` lines, so the shell value is blanked."""
    shimmed.log.write_text('')
    script = (
        f'OP_SOURCE_ONLY=1 source "{SCRIPT}"; OP_PROJECT=opinst-test; OP_DIR="{inst}"; '
        'load_compose_files_lib "$OP_DIR"; dc config >/dev/null'
    )
    done = subprocess.run(
        ['bash', '-c', script],
        check=False,
        cwd=str(shimmed.root),
        env=shimmed.env(OP_FOOTPRINT=''),
        capture_output=True,
        text=True,
        timeout=60,
        start_new_session=True,
    )
    assert done.returncode == 0, done.stderr
    lines = [ln for ln in shimmed.log.read_text().splitlines() if ln.startswith('docker compose')]
    assert lines, shimmed.log.read_text()
    return _files(lines[-1])


def _cli_files(shimmed: Shimmed, inst: Path) -> list[str]:
    shimmed.flag('allow_mutations')
    assert cli(shimmed, inst, 'stop', OP_FOOTPRINT='').returncode == 0
    downs = [ln for ln in shimmed.mutating_docker_calls() if ln.endswith(' down')]
    assert downs, shimmed.mutating_docker_calls()
    return _files(downs[-1])


@pytest.mark.parametrize('case', sorted(CASES))
def test_the_installer_and_the_cli_pass_the_same_files_for_the_same_env(
    shimmed: Shimmed, inst: Path, case: str
) -> None:
    env_lines, present, expected = CASES[case]
    _prepare(inst, env_lines, present)
    from_installer = _installer_files(shimmed, inst)
    from_cli = _cli_files(shimmed, inst)
    assert from_installer == from_cli
    assert from_cli == [
        f'{inst}/docker-compose.yml',
        *(f'{inst}/docker-compose.{n}.yml' for n in expected),
    ]


def _file_args_env(tmp_path: Path, env_lines: list[str], shell: str = '') -> str:
    """What ``compose_file_args`` leaves exported for an install with these ``.env`` lines."""
    (tmp_path / '.env').write_text('\n'.join(env_lines) + '\n')
    (tmp_path / 'docker-compose.yml').write_text('services: {}\n')
    (tmp_path / 'docker-compose.home.yml').write_text('services: {}\n')
    lib = SCRIPT.parent / 'scripts' / 'lib' / 'compose_files.sh'
    done = subprocess.run(
        [
            'bash',
            '-c',
            f'{shell} source "{lib}"; compose_file_args "{tmp_path}"; echo "q=${{OP_HOME_CURATION_QUEUES:-}}"',
        ],
        check=True,
        capture_output=True,
        text=True,
        env={'PATH': '/usr/bin:/bin'},
        timeout=60,
    )
    return done.stdout.strip()


def test_the_curation_tier_adds_its_three_queues_to_the_home_bulk_worker(tmp_path: Path) -> None:
    lines = ['OP_FOOTPRINT=tiny', 'COMPOSE_PROFILES=curation,cropwright']
    assert _file_args_env(tmp_path, lines) == 'q=cluster,autolabel,assist_loop'


def test_without_the_curation_tier_the_home_worker_reads_the_core_queues_only(
    tmp_path: Path,
) -> None:
    assert _file_args_env(tmp_path, ['OP_FOOTPRINT=small', 'COMPOSE_PROFILES=cropwright']) == 'q='


def test_a_value_the_user_set_is_kept_and_a_standard_footprint_derives_nothing(
    tmp_path: Path,
) -> None:
    lines = ['OP_FOOTPRINT=tiny', 'COMPOSE_PROFILES=curation']
    assert _file_args_env(tmp_path, lines, 'export OP_HOME_CURATION_QUEUES=cluster;') == 'q=cluster'
    assert _file_args_env(tmp_path, ['OP_FOOTPRINT=standard', 'COMPOSE_PROFILES=curation']) == 'q='
