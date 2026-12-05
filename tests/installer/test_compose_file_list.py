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
    'ingest-focus',
    'faces-off',
    'data-dir',
    'triton-cards',
    'source-roots',
    'quarantine',
    'local',
)
# case name -> (.env lines, overlay files present, overlays expected after the base file, in order)
CASES = {
    'none': ([], (), []),
    'data-dir': (['OP_DATA_DIR=/srv/opdata'], ('data-dir',), ['data-dir']),
    'faces-off': (['OP_FACES_ENABLED=false'], ('faces-off',), ['faces-off']),
    # ingest-focus already omits the face models and both replace `command`: never both
    'ingest-and-faces-off': (
        ['OP_LOAD_PROFILE=ingest', 'OP_FACES_ENABLED=false'],
        ('ingest-focus', 'faces-off'),
        ['ingest-focus'],
    ),
    'local': ([], ('local',), ['local']),
    'source-roots': ([], ('source-roots',), ['source-roots']),
    # the overlay is added only when the install switches it on, even if the file is shipped
    'quarantine-on': (['OP_QUARANTINE_OVERLAY=true'], ('quarantine',), ['quarantine']),
    'quarantine-off': (['OP_QUARANTINE_OVERLAY=false'], ('quarantine',), []),
    'quarantine-unset': ([], ('quarantine',), []),
    'quarantine-on-without-file': (['OP_QUARANTINE_OVERLAY=true'], (), []),
    'everything': (
        ['OP_DATA_DIR=/srv/opdata', 'OP_FACES_ENABLED=off', 'OP_QUARANTINE_OVERLAY=on'],
        ('faces-off', 'data-dir', 'triton-cards', 'source-roots', 'quarantine', 'local'),
        ['faces-off', 'data-dir', 'triton-cards', 'source-roots', 'quarantine', 'local'],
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
    """The -f list the installer's dc() passes to compose for this install."""
    shimmed.log.write_text('')
    script = (
        f'OP_SOURCE_ONLY=1 source "{SCRIPT}"; OP_PROJECT=opinst-test; OP_DIR="{inst}"; '
        'load_compose_files_lib "$OP_DIR"; dc config >/dev/null'
    )
    done = subprocess.run(
        ['bash', '-c', script],
        check=False,
        cwd=str(shimmed.root),
        env=shimmed.env(),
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
    assert cli(shimmed, inst, 'stop').returncode == 0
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
