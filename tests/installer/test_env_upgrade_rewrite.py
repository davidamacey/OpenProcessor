"""An upgrade rewrites a 0.7.0 ``.env`` once into the short starter file (plan 25 card E4a, section 4.4 step 4).

The new ``.env`` is the starter template with the old file's starter values filled in, then one block "Your settings
kept from 0.7.0" with every other uncommented line of the old file that a person set: a name whose value equals what
the installer computed (``.install/managed.env``) or the 0.7.0 template default is dropped. The old file stays as
``.env.pre-0.8.0`` (mode 600). Nothing a person set is lost, and a second run changes nothing.
"""

from __future__ import annotations

import re
import shutil
import stat
import subprocess
from typing import TYPE_CHECKING

from installer_harness import REPO_ROOT, install
from test_settings_import_run import _v070_install


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

LIB = REPO_ROOT / 'scripts' / 'lib'
HEADER = (REPO_ROOT / 'env.template').read_text().splitlines()[0]
_ASSIGNED = re.compile(r'^([A-Z_][A-Z0-9_]*)=(.*)$', re.MULTILINE)

OLD_ENV = """\
# my notes about this install
COMPOSE_PROJECT_NAME=photos
API_PORT=4650
PHONE_UPLOAD_PORT=4617
OP_FACES_ENABLED=false
GPU_PROFILE=small
API_WORKERS=8
GRAFANA_PORT=4605
OP_PG_SHARED_BUFFERS=9GB
OP_PG_WORK_MEM=64MB
MY_OWN_SETTING=hello world
#OP_PUBLIC_URL=https://commented.example
"""
OLD_MANAGED = 'GPU_PROFILE=small\nAPI_WORKERS=8\nOP_PG_SHARED_BUFFERS=4GB\nOP_PG_WORK_MEM=64MB\n'


def _bash(script: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ['bash', '-c', script],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
        env={'PATH': '/usr/bin:/bin'},
    )


def _project(tmp_path: Path) -> Path:
    proj = tmp_path / 'proj'
    (proj / '.install').mkdir(parents=True)
    shutil.copy(REPO_ROOT / 'env.template', proj / 'env.template')
    (proj / '.env').write_text(OLD_ENV)
    (proj / '.env').chmod(0o644)
    (proj / '.install' / 'managed.env').write_text(OLD_MANAGED)
    return proj


def _generate(proj: Path) -> subprocess.CompletedProcess:
    return _bash(
        f'source "{LIB}/env_generator.sh"; env_generate "{proj}/env.template" "{proj}/.env"'
    )


def test_the_old_file_becomes_the_starter_with_its_starter_values_filled_in(tmp_path: Path) -> None:
    proj = _project(tmp_path)
    done = _generate(proj)
    assert done.returncode == 0, done.stderr
    text = (proj / '.env').read_text()
    assert text.splitlines()[0] == HEADER
    values = dict(_ASSIGNED.findall(text))
    assert values['COMPOSE_PROJECT_NAME'] == 'photos'
    assert values['API_PORT'] == '4650'
    assert values['OP_FACES_ENABLED'] == 'false'
    assert stat.S_IMODE((proj / '.env').stat().st_mode) == 0o600


def test_only_what_a_person_set_is_kept_after_the_starter_values(tmp_path: Path) -> None:
    proj = _project(tmp_path)
    done = _generate(proj)
    assert done.returncode == 0
    assert 'your own value of OP_PG_SHARED_BUFFERS stays and wins' in done.stdout
    text = (proj / '.env').read_text()
    block = text.split('Your settings kept from 0.7.0', 1)[1]
    kept = dict(_ASSIGNED.findall(block))
    assert kept == {'OP_PG_SHARED_BUFFERS': '9GB', 'MY_OWN_SETTING': 'hello world'}
    # computed values equal to managed.env, 0.7.0 template defaults and starter names are not repeated there
    for dropped in ('GPU_PROFILE', 'API_WORKERS', 'OP_PG_WORK_MEM', 'GRAFANA_PORT', 'API_PORT'):
        assert dropped not in kept


def test_the_old_file_is_kept_whole_as_pre_080_in_mode_600(tmp_path: Path) -> None:
    proj = _project(tmp_path)
    assert _generate(proj).returncode == 0
    old = proj / '.env.pre-0.8.0'
    assert old.read_text() == OLD_ENV
    assert stat.S_IMODE(old.stat().st_mode) == 0o600


def test_a_second_run_changes_nothing_and_keeps_the_first_backup(tmp_path: Path) -> None:
    proj = _project(tmp_path)
    assert _generate(proj).returncode == 0
    first = (proj / '.env').read_text()
    assert _generate(proj).returncode == 0
    assert (proj / '.env').read_text() == first
    assert (proj / '.env.pre-0.8.0').read_text() == OLD_ENV


def test_no_value_reaches_an_argument(tmp_path: Path) -> None:
    """awk is the only program that sees the values; a wrapper in front of it records every argument it gets."""
    proj = _project(tmp_path)
    (proj / '.env').write_text(OLD_ENV + 'OP_SECRET_LOOKING_THING=hunter2-value\n')
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    wrapper = bin_dir / 'awk'
    wrapper.write_text(
        f'#!/bin/bash\nprintf "%s\\n" "$@" >> "{tmp_path}/argv"\nexec /usr/bin/awk "$@"\n'
    )
    wrapper.chmod(0o755)
    done = subprocess.run(
        [
            'bash',
            '-c',
            f'source "{LIB}/env_generator.sh"; env_generate "{proj}/env.template" "{proj}/.env"',
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
        env={'PATH': f'{bin_dir}:/usr/bin:/bin'},
    )
    assert done.returncode == 0, done.stderr
    assert 'hunter2-value' in (proj / '.env').read_text()
    argv = (tmp_path / 'argv').read_text()
    assert 'GRAFANA_PORT=4605' in argv  # the wrapper ran: awk got the defaults, which are no secret
    assert 'hunter2-value' not in argv
    assert 'hello world' not in argv


def test_an_upgrade_of_an_installed_070_env_keeps_every_value_a_person_set(
    shimmed: Shimmed,
) -> None:
    inst = _v070_install(shimmed)
    old = (
        (inst / '.env').read_text().split('\n', 1)[1]
    )  # without the starter file's header: the shape of 0.7.0
    (inst / '.env').write_text(
        '# =====\n# OpenProcessor Configuration Template\n'
        + old
        + 'OP_PG_SHARED_BUFFERS=9GB\nMY_OWN_SETTING=hello world\n'
    )
    done = install(shimmed, '--yes')
    assert done.returncode == 0, done.stderr[-3000:]
    text = (inst / '.env').read_text()
    assert text.splitlines()[0] == HEADER
    values = dict(_ASSIGNED.findall(text))
    assert values['OP_PG_SHARED_BUFFERS'] == '9GB'
    assert values['MY_OWN_SETTING'] == 'hello world'
    assert 'Your settings kept from 0.7.0' in text
    assert (inst / '.env.pre-0.8.0').is_file()
    assert 'MY_OWN_SETTING=hello world' in (inst / '.env.pre-0.8.0').read_text()
