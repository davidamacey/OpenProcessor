"""One-command stack operations of the deploy CLI: `quarantine on|off|status`, and the sweep of the
half-renamed containers an interrupted `up` leaves behind.

Compose creates the replacement of a changed container under `<12-hex of the old id>_<name>`, removes the
old one and only then renames the replacement. An interrupt in between leaves a never-started `created`
container with the hex name; the next `up` reuses it and fails with "container ... has no healthcheck
configured" (docker/compose#9718-class reports; seen at https://github.com/agent-CI-Infra/bot/issues/264).
Every run uses the shimmed docker: no daemon.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import test_cli_project
from installer_harness import PROJECT
from test_cli_project import cli


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

inst = test_cli_project.inst

SECRET = 'hunter2-not-for-output'


def _env_lines(inst: Path) -> list[str]:
    return (inst / '.env').read_text().splitlines()


def _quarantine_setup(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('allow_mutations')
    (inst / 'deploy/compose/docker-compose.quarantine.yml').write_text('services: {}\n')
    with (inst / '.env').open('a') as fh:
        fh.write(f'\nSOME_PASSWORD={SECRET}\n')


def _up_lines(shimmed: Shimmed) -> list[str]:
    return [ln for ln in shimmed.mutating_docker_calls() if ' up -d' in ln]


def test_quarantine_on_sets_the_key_adds_the_overlay_and_reports_the_mount(
    shimmed: Shimmed, inst: Path
) -> None:
    _quarantine_setup(shimmed, inst)
    shimmed.flag('api_container')
    shimmed.flag('api_mount_rw', 'true\n')
    done = cli(shimmed, inst, 'quarantine', 'on')
    assert done.returncode == 0, done.stderr
    assert 'OP_QUARANTINE_OVERLAY' not in '\n'.join(_env_lines(inst))
    assert (inst / '.install' / 'managed.env').read_text().splitlines().count(
        'OP_QUARANTINE_OVERLAY=true'
    ) == 1
    ups = _up_lines(shimmed)
    assert len(ups) == 1
    assert f'-f {inst}/deploy/compose/docker-compose.quarantine.yml' in ups[0]
    assert ups[0].endswith(' up -d')
    assert 'writable' in done.stdout
    assert SECRET not in done.stdout + done.stderr


def test_quarantine_off_turns_the_overlay_off_and_reports_read_only(
    shimmed: Shimmed, inst: Path
) -> None:
    _quarantine_setup(shimmed, inst)
    with (inst / '.env').open('a') as fh:
        fh.write('OP_QUARANTINE_OVERLAY=true\n')
    shimmed.flag('api_container')
    shimmed.flag('api_mount_rw', 'false\n')
    done = cli(shimmed, inst, 'quarantine', 'off')
    assert done.returncode == 0, done.stderr
    assert 'OP_QUARANTINE_OVERLAY=true' not in _env_lines(inst)
    assert 'OP_QUARANTINE_OVERLAY=false' in (inst / '.install' / 'managed.env').read_text()
    ups = _up_lines(shimmed)
    assert len(ups) == 1
    assert 'deploy/compose/docker-compose.quarantine.yml' not in ups[0]
    assert 'read-only' in done.stdout
    assert SECRET not in done.stdout + done.stderr


def test_quarantine_status_changes_nothing(shimmed: Shimmed, inst: Path) -> None:
    _quarantine_setup(shimmed, inst)
    with (inst / '.env').open('a') as fh:
        fh.write('OP_QUARANTINE_OVERLAY=true\n')
    shimmed.flag('api_container')
    shimmed.flag('api_mount_rw', 'true\n')
    before = (inst / '.env').read_text()
    done = cli(shimmed, inst, 'quarantine', 'status')
    assert done.returncode == 0, done.stderr
    assert 'quarantine: on' in done.stdout
    assert 'writable' in done.stdout
    assert (inst / '.env').read_text() == before
    assert shimmed.mutating_docker_calls() == []
    assert SECRET not in done.stdout + done.stderr


def test_quarantine_status_with_the_api_down_says_so(shimmed: Shimmed, inst: Path) -> None:
    _quarantine_setup(shimmed, inst)
    done = cli(shimmed, inst, 'quarantine', 'status')
    assert done.returncode == 0, done.stderr
    assert 'quarantine: off' in done.stdout
    assert 'api is not running' in done.stdout


def test_quarantine_on_without_the_overlay_file_refuses_and_writes_nothing(
    shimmed: Shimmed, inst: Path
) -> None:
    shimmed.flag('allow_mutations')
    (inst / 'deploy/compose/docker-compose.quarantine.yml').unlink(missing_ok=True)
    before = (inst / '.env').read_text()
    done = cli(shimmed, inst, 'quarantine', 'on')
    assert done.returncode != 0
    assert 'deploy/compose/docker-compose.quarantine.yml' in done.stdout + done.stderr
    assert (inst / '.env').read_text() == before
    assert _up_lines(shimmed) == []


def test_quarantine_refuses_an_unknown_word(shimmed: Shimmed, inst: Path) -> None:
    done = cli(shimmed, inst, 'quarantine', 'maybe')
    assert done.returncode == 2
    assert 'usage: openprocessor quarantine' in done.stdout + done.stderr


# --- leftovers of an interrupted recreate -------------------------------------------------------

LEFT = f'0123456789ab_{PROJECT}-api-py-1'


def _rows(inst: Path) -> list[tuple[str, str, str, str]]:
    wd = str(inst)
    return [
        (PROJECT, wd, LEFT, ''),
        (PROJECT, wd, f'{PROJECT}-api-py-1', ''),
        (PROJECT, wd, f'ffffffffffff_{PROJECT}x-api-1', ''),
        (PROJECT, wd, f'0123456789a_{PROJECT}-api-1', ''),
    ]


def _removed(shimmed: Shimmed) -> list[str]:
    return [ln for ln in shimmed.mutating_docker_calls() if ln.startswith('docker rm ')]


def test_start_removes_only_this_projects_created_hex_named_leftovers_before_up(
    shimmed: Shimmed, inst: Path
) -> None:
    shimmed.flag('allow_mutations')
    shimmed.containers(_rows(inst))
    done = cli(shimmed, inst, 'start')
    assert done.returncode == 0, done.stderr
    calls = shimmed.mutating_docker_calls()
    assert _removed(shimmed) == [f'docker rm {LEFT}']
    assert calls.index(f'docker rm {LEFT}') < calls.index(_up_lines(shimmed)[0])
    ps = [
        ln for ln in shimmed.log_lines('docker') if ' ps ' in f' {ln} ' and 'status=created' in ln
    ]
    assert ps
    assert f'label=com.docker.compose.project={PROJECT}' in ps[0]


def test_start_with_no_leftovers_removes_nothing(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('allow_mutations')
    shimmed.containers([_rows(inst)[1]])
    assert cli(shimmed, inst, 'start').returncode == 0
    assert _removed(shimmed) == []


def test_a_quarantine_recreate_also_sweeps_the_leftovers(shimmed: Shimmed, inst: Path) -> None:
    _quarantine_setup(shimmed, inst)
    shimmed.containers(_rows(inst))
    assert cli(shimmed, inst, 'quarantine', 'on').returncode == 0
    assert _removed(shimmed) == [f'docker rm {LEFT}']
