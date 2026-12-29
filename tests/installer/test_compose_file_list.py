"""One list of compose files for the CLI and the installer (scripts/lib/compose_files.sh).

The installer once ran `docker compose -f docker-compose.yml` alone, so the postgres it started for
the dump before an upgrade of a data-dir install sat on a new empty named volume and the dump failed.
Docs: https://docs.docker.com/compose/how-tos/multiple-compose-files/merge/ (files merge in order),
https://docs.docker.com/reference/cli/docker/compose/ (-f, --project-directory).
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import test_cli_project
from installer_harness import SCRIPT
from test_cli_project import cli


if TYPE_CHECKING:
    from installer_harness import Shimmed

inst = test_cli_project.inst

OVERLAYS = (
    'home',
    'data-dir',
    'backup-nas',
    'engine-published',
    'pgbouncer',
    'source-roots',
    'quarantine',
    'local',
)
# The shipped overlays live in deploy/compose; the generated source-roots file and the user's own
# docker-compose.local.yml sit beside .env.
TRACKED = {'home', 'data-dir', 'backup-nas', 'engine-published', 'pgbouncer', 'quarantine'}


def _overlay_path(root: Path | str, name: str) -> Path:
    folder = Path(root) / 'deploy' / 'compose' if name in TRACKED else Path(root)
    return folder / f'docker-compose.{name}.yml'


# case name -> (.env lines, overlay files present, overlays expected after the base file, in order)
CASES = {
    'none': ([], (), []),
    'data-dir': (['OP_DATA_DIR=/srv/opdata'], ('data-dir',), ['data-dir']),
    # faces off changes OP_MODEL_PRELOAD (compose_model_preload), never the file list
    'faces-off': (['OP_FACES_ENABLED=false'], (), []),
    'local': ([], ('local',), ['local']),
    'source-roots': ([], ('source-roots',), ['source-roots']),
    # the overlay is added only when the install switches it on, even if the file is shipped
    'quarantine-on': (['OP_QUARANTINE_OVERLAY=true'], ('quarantine',), ['quarantine']),
    'quarantine-off': (['OP_QUARANTINE_OVERLAY=false'], ('quarantine',), []),
    'quarantine-unset': ([], ('quarantine',), []),
    'quarantine-on-without-file': (['OP_QUARANTINE_OVERLAY=true'], (), []),
    # the home layout follows OP_LAYOUT (the footprint's own when unset), never the file alone
    'home-tiny': (['OP_FOOTPRINT=tiny'], ('home',), ['home']),
    'home-small': (['OP_FOOTPRINT=small'], ('home',), ['home']),
    'home-standard-unset-layout': (['OP_FOOTPRINT=standard'], ('home',), []),
    'home-unset': ([], ('home',), []),
    'home-without-file': (['OP_LAYOUT=home'], (), []),
    'layout-home': (['OP_LAYOUT=home'], ('home',), ['home']),
    'layout-home-on-standard': (['OP_LAYOUT=home', 'OP_FOOTPRINT=standard'], ('home',), ['home']),
    'layout-scale': (['OP_LAYOUT=scale', 'OP_FOOTPRINT=standard'], ('home',), []),
    'layout-beats-footprint': (['OP_LAYOUT=scale', 'OP_FOOTPRINT=tiny'], ('home',), []),
    'layout-upper-case': (['OP_LAYOUT=HOME'], ('home',), ['home']),
    # the data directory and the NAS place are the base overlays on both layouts: backup-worker is one
    # container on home too, so no home-only file carries them
    'home-data-dir': (
        ['OP_LAYOUT=home', 'OP_DATA_DIR=/srv/opdata'],
        ('home', 'data-dir'),
        ['home', 'data-dir'],
    ),
    'scale-data-dir': (
        ['OP_LAYOUT=scale', 'OP_DATA_DIR=/srv/opdata'],
        ('home', 'data-dir'),
        ['data-dir'],
    ),
    # the NAS backup place is mounted only while OP_BACKUP_NAS_DIR names a folder
    'backup-nas': (['OP_BACKUP_NAS_DIR=/srv/backup-share/op'], ('backup-nas',), ['backup-nas']),
    'backup-nas-unset': ([], ('backup-nas',), []),
    'backup-nas-without-file': (['OP_BACKUP_NAS_DIR=/srv/backup-share/op'], (), []),
    'home-backup-nas': (
        ['OP_LAYOUT=home', 'OP_BACKUP_NAS_DIR=/srv/backup-share/op'],
        ('home', 'backup-nas'),
        ['home', 'backup-nas'],
    ),
    # the engine's signed port is published only while OP_ENGINE_BIND_ADDRESS names where
    'engine-published': (
        ['OP_ENGINE_BIND_ADDRESS=127.0.0.1'],
        ('engine-published',),
        ['engine-published'],
    ),
    'engine-published-unset': (['OP_ENGINE_PORT=4620'], ('engine-published',), []),
    'engine-published-without-file': (['OP_ENGINE_BIND_ADDRESS=127.0.0.1'], (), []),
    # the PgBouncer pooler: OP_DB_POOLER=pgbouncer in .env adds it on the scale layout, so a restart keeps it
    'pgbouncer': (['OP_DB_POOLER=pgbouncer', 'OP_LAYOUT=scale'], ('pgbouncer',), ['pgbouncer']),
    'pgbouncer-unset': (['OP_LAYOUT=scale'], ('pgbouncer',), []),
    'pgbouncer-off': (['OP_DB_POOLER=none', 'OP_LAYOUT=scale'], ('pgbouncer',), []),
    # the combined home container has no pooler (the overlay says so in its header)
    'pgbouncer-on-home': (
        ['OP_DB_POOLER=pgbouncer', 'OP_LAYOUT=home'],
        ('home', 'pgbouncer'),
        ['home'],
    ),
    'pgbouncer-after-nas-before-source-roots': (
        ['OP_DB_POOLER=pgbouncer', 'OP_BACKUP_NAS_DIR=/srv/backup-share/op', 'OP_LAYOUT=scale'],
        ('backup-nas', 'pgbouncer', 'source-roots'),
        ['backup-nas', 'pgbouncer', 'source-roots'],
    ),
    'everything': (
        ['OP_DATA_DIR=/srv/opdata', 'OP_FACES_ENABLED=off', 'OP_QUARANTINE_OVERLAY=on'],
        ('data-dir', 'source-roots', 'quarantine', 'local'),
        ['data-dir', 'source-roots', 'quarantine', 'local'],
    ),
}


def _files(line: str) -> list[str]:
    return re.findall(r' -f (\S+)', line)


def _prepare(inst: Path, env_lines: list[str], present: tuple[str, ...]) -> None:
    (inst / 'deploy' / 'compose').mkdir(parents=True, exist_ok=True)
    for name in OVERLAYS:
        _overlay_path(inst, name).unlink(missing_ok=True)
    for name in present:
        _overlay_path(inst, name).write_text('services: {}\n')
    # the installer wrote the layout of the install it made; a case sets its own, or none (the footprint's own)
    env = inst / '.env'
    env.write_text(
        ''.join(ln + '\n' for ln in env.read_text().splitlines() if not ln.startswith('OP_LAYOUT='))
    )
    with env.open('a') as fh:
        fh.write('\n' + '\n'.join(env_lines) + '\n')


def _installer_files(shimmed: Shimmed, inst: Path) -> list[str]:
    """The -f list the installer's dc() passes to compose for this install. The harness pins
    ``OP_FOOTPRINT=standard`` and ``OP_LAYOUT=scale`` in the shell, which Compose's order puts before
    ``.env``; the footprint and layout of a case come from its ``.env`` lines, so the shell values are
    blanked."""
    shimmed.log.write_text('')
    script = (
        f'OP_SOURCE_ONLY=1 source "{SCRIPT}"; OP_PROJECT=opinst-test; OP_DIR="{inst}"; '
        'load_compose_files_lib "$OP_DIR"; dc config >/dev/null'
    )
    done = subprocess.run(
        ['bash', '-c', script],
        check=False,
        cwd=str(shimmed.root),
        env=shimmed.env(OP_FOOTPRINT='', OP_LAYOUT=''),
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
    assert cli(shimmed, inst, 'stop', OP_FOOTPRINT='', OP_LAYOUT='').returncode == 0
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
        *(str(_overlay_path(inst, n)) for n in expected),
    ]


def _file_args_env(
    tmp_path: Path,
    env_lines: list[str],
    shell: str = '',
    *,
    checkout: bool = False,
    overlays: tuple[str, ...] = (),
) -> str:
    """What ``compose_file_args`` leaves exported for an install with these ``.env`` lines."""
    (tmp_path / '.env').write_text('\n'.join(env_lines) + '\n')
    (tmp_path / 'docker-compose.yml').write_text('services: {}\n')
    (tmp_path / 'deploy' / 'compose').mkdir(parents=True, exist_ok=True)
    (tmp_path / 'deploy/compose/docker-compose.home.yml').write_text('services: {}\n')
    for name in overlays:
        (tmp_path / f'deploy/compose/docker-compose.{name}.yml').write_text('services: {}\n')
    if checkout:
        (tmp_path / 'src').mkdir()
        (tmp_path / 'src' / 'main.py').write_text('')
        (tmp_path / 'deploy/compose/docker-compose.dev.yml').write_text('services: {}\n')
        (tmp_path / 'deploy/compose/docker-compose.home-dev.yml').write_text('services: {}\n')
    lib = SCRIPT.parent / 'scripts' / 'lib' / 'compose_files.sh'
    done = subprocess.run(
        [
            'bash',
            '-c',
            (
                f'{shell} source "{lib}"; compose_file_args "{tmp_path}"; '
                'echo "c=${OP_HOME_CURATION:-}"; echo "f=${COMPOSE_FILE_ARGS[*]}"'
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
        env={'PATH': '/usr/bin:/bin'},
        timeout=60,
    )
    return done.stdout.strip()


def _curation(out: str) -> str:
    return out.splitlines()[0]


def test_the_curation_tier_switches_the_home_curation_members_on(tmp_path: Path) -> None:
    lines = ['OP_LAYOUT=home', 'COMPOSE_PROFILES=curation,cropwright']
    assert _curation(_file_args_env(tmp_path, lines)) == 'c=1'


def test_without_the_curation_tier_the_home_container_reads_the_core_queues_only(
    tmp_path: Path,
) -> None:
    out = _file_args_env(tmp_path, ['OP_FOOTPRINT=small', 'COMPOSE_PROFILES=cropwright'])
    assert _curation(out) == 'c='


def test_a_value_the_user_set_is_kept_and_a_scale_layout_derives_nothing(tmp_path: Path) -> None:
    lines = ['OP_LAYOUT=home', 'COMPOSE_PROFILES=curation']
    assert _curation(_file_args_env(tmp_path, lines, 'export OP_HOME_CURATION=0;')) == 'c=0'
    scale = ['OP_LAYOUT=scale', 'OP_FOOTPRINT=standard', 'COMPOSE_PROFILES=curation']
    assert _curation(_file_args_env(tmp_path, scale)) == 'c='


def test_a_checkout_on_home_adds_the_dev_overlay_then_the_home_overlay_then_its_dev_twin(
    tmp_path: Path,
) -> None:
    out = _file_args_env(tmp_path, ['OP_LAYOUT=home'], checkout=True)
    files = [f for f in out.splitlines()[1].removeprefix('f=').split() if f != '-f']
    assert [Path(f).relative_to(tmp_path).as_posix() for f in files] == [
        'docker-compose.yml',
        'deploy/compose/docker-compose.dev.yml',
        'deploy/compose/docker-compose.home.yml',
        'deploy/compose/docker-compose.home-dev.yml',
    ]


def test_a_checkout_on_scale_has_no_home_dev_overlay(tmp_path: Path) -> None:
    out = _file_args_env(tmp_path, ['OP_LAYOUT=scale'], checkout=True)
    assert 'home' not in out.splitlines()[1]


OLD_RELEASE_MANIFEST = (
    'docker-compose.yml\ndocker-compose.data-dir.yml\tR optional\nsetup-openprocessor.sh\texec\n'
)


def test_an_install_from_before_the_overlays_moved_is_listed_from_where_it_keeps_them(
    shimmed: Shimmed, inst: Path
) -> None:
    """The dump before an upgrade runs the NEW release's file list on the OLD install, whose overlays
    still sit beside the base file: a data-dir install must be dumped from its own data, not a new volume."""
    _prepare(inst, ['OP_DATA_DIR=/srv/opdata'], ())
    shutil.rmtree(inst / 'deploy' / 'compose')
    (inst / 'release-manifest.txt').write_text(OLD_RELEASE_MANIFEST)
    (inst / 'docker-compose.data-dir.yml').write_text('services: {}\n')
    assert _installer_files(shimmed, inst) == [
        f'{inst}/docker-compose.yml',
        f'{inst}/docker-compose.data-dir.yml',
    ]


def test_the_undo_of_an_upgrade_lists_the_old_files_while_the_new_overlays_are_still_there(
    shimmed: Shimmed, inst: Path
) -> None:
    """undo_changed_install puts the old release's files back and leaves the files only the new release has
    (deploy/compose/*): the install is the old release, so its list is the old one, not the new overlays on the
    old base file. The installed manifest says which release the files are."""
    _prepare(inst, ['OP_DATA_DIR=/srv/opdata'], ('data-dir',))
    (inst / 'release-manifest.txt').write_text(OLD_RELEASE_MANIFEST)
    (inst / 'docker-compose.data-dir.yml').write_text('services: {}\n')
    assert (inst / 'deploy' / 'compose' / 'docker-compose.data-dir.yml').is_file()
    assert _installer_files(shimmed, inst) == [
        f'{inst}/docker-compose.yml',
        f'{inst}/docker-compose.data-dir.yml',
    ]


@pytest.mark.parametrize(
    ('shell', 'env_lines', 'overlay'),
    [
        ('export OP_DATA_DIR=/srv/opdata;', [], 'data-dir'),
        ('export OP_BACKUP_NAS_DIR=/srv/backup-share/op;', [], 'backup-nas'),
        ('export OP_QUARANTINE_OVERLAY=true;', [], 'quarantine'),
        ('export OP_DB_POOLER=pgbouncer;', ['OP_LAYOUT=scale'], 'pgbouncer'),
    ],
)
def test_a_setting_in_the_process_environment_switches_an_overlay_on_like_compose_reads_it(
    tmp_path: Path, shell: str, env_lines: list[str], overlay: str
) -> None:
    """Compose reads a variable set in the process environment before .env (Docker docs, "Environment
    variables precedence": https://docs.docker.com/compose/how-tos/environment-variables/envvars-precedence/),
    so `OP_DATA_DIR=/x make up` and `OP_DATA_DIR=/x ./openprocessor start` pick the same overlay."""
    out = _file_args_env(tmp_path, env_lines, shell, overlays=(overlay,))
    assert f'deploy/compose/docker-compose.{overlay}.yml' in out.splitlines()[1]


def test_a_process_environment_value_beats_the_one_in_env(tmp_path: Path) -> None:
    out = _file_args_env(
        tmp_path,
        ['OP_QUARANTINE_OVERLAY=true'],
        'export OP_QUARANTINE_OVERLAY=false;',
        overlays=('quarantine',),
    )
    assert 'quarantine' not in out.splitlines()[1]


def test_pgbouncer_asked_for_without_its_overlay_file_fails_naming_the_setting(
    tmp_path: Path,
) -> None:
    """The install bundle does not ship the overlay (checkout only): running on without a pooler would
    hand every service the direct host the person asked to avoid, so the list refuses."""
    (tmp_path / 'docker-compose.yml').write_text('services: {}\n')
    (tmp_path / '.env').write_text('OP_DB_POOLER=pgbouncer\nOP_LAYOUT=scale\n')
    lib = SCRIPT.parent / 'scripts' / 'lib' / 'compose_files.sh'
    done = subprocess.run(
        ['bash', '-c', f'source "{lib}"; compose_file_args "{tmp_path}"'],
        check=False,
        capture_output=True,
        text=True,
        env={'PATH': '/usr/bin:/bin'},
        timeout=60,
    )
    assert done.returncode != 0
    assert 'OP_DB_POOLER=pgbouncer' in done.stderr
    assert 'docker-compose.pgbouncer.yml' in done.stderr
