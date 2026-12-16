"""`./openprocessor user service-keys` and the link commands: service-keys runs ``scripts.admin.service_keys`` in the API image with the
service-key folder mounted writable, and forwards only the flags it knows."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import test_cli_project
from test_cli_project import cli


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

inst = test_cli_project.inst


def _run_lines(shimmed: Shimmed) -> list[str]:
    return [ln for ln in shimmed.mutating_docker_calls() if ' run ' in ln]


def test_service_keys_runs_the_admin_script_with_the_key_folder_mounted(
    shimmed: Shimmed, inst: Path
) -> None:
    shimmed.flag('allow_mutations')
    done = cli(shimmed, inst, 'user', 'service-keys')
    assert done.returncode == 0, done.stderr
    runs = _run_lines(shimmed)
    assert runs, shimmed.mutating_docker_calls()
    assert 'python -m scripts.admin.service_keys' in runs[-1]
    assert f'{inst}/secrets/service_keys:/out' in runs[-1]
    assert '--out-dir /out' in runs[-1]
    assert '--rotate' not in runs[-1]
    assert (inst / 'secrets' / 'service_keys' / 'detection-worker').is_file()


def test_rotate_and_service_are_forwarded(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('allow_mutations')
    done = cli(shimmed, inst, 'user', 'service-keys', '--rotate', '--service', 'vlm-worker')
    assert done.returncode == 0, done.stderr
    assert _run_lines(shimmed)[-1].rstrip().endswith('--rotate --service vlm-worker')


@pytest.mark.parametrize(
    'args',
    [[], ['wipe'], ['service-keys', '--bogus'], ['service-keys', '--service']],
)
def test_unknown_usage_exits_2_without_running(
    shimmed: Shimmed, inst: Path, args: list[str]
) -> None:
    shimmed.flag('allow_mutations')
    done = cli(shimmed, inst, 'user', *args)
    assert done.returncode == 2
    assert _run_lines(shimmed) == []


def test_setup_link_runs_the_users_script_in_the_api_image(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('allow_mutations')
    done = cli(shimmed, inst, 'user', 'setup-link')
    assert done.returncode == 0, done.stderr
    assert (
        _run_lines(shimmed)[-1]
        .rstrip()
        .endswith(
            'python -m scripts.admin.users setup-link --no-web-app --api-url http://127.0.0.1:4603'
        )
    )


@pytest.mark.parametrize('state', ['on', 'off'])
def test_password_sign_in_runs_the_users_script_with_the_state(
    shimmed: Shimmed, inst: Path, state: str
) -> None:
    shimmed.flag('allow_mutations')
    done = cli(shimmed, inst, 'user', 'password-sign-in', state)
    assert done.returncode == 0, done.stderr
    assert (
        _run_lines(shimmed)[-1]
        .rstrip()
        .endswith(f'python -m scripts.admin.users password-sign-in {state}')
    )


@pytest.mark.parametrize('args', [[], ['maybe'], ['on', 'off']])
def test_password_sign_in_needs_exactly_on_or_off(
    shimmed: Shimmed, inst: Path, args: list[str]
) -> None:
    shimmed.flag('allow_mutations')
    done = cli(shimmed, inst, 'user', 'password-sign-in', *args)
    assert done.returncode == 2
    assert _run_lines(shimmed) == []


def test_reset_link_forwards_the_email(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('allow_mutations')
    done = cli(shimmed, inst, 'user', 'reset-link', 'ben@example.test')
    assert done.returncode == 0, done.stderr
    assert (
        _run_lines(shimmed)[-1]
        .rstrip()
        .endswith(
            'python -m scripts.admin.users reset-link ben@example.test '
            '--no-web-app --api-url http://127.0.0.1:4603'
        )
    )


def test_a_link_without_a_web_app_names_this_installs_own_api_address(
    shimmed: Shimmed, inst: Path
) -> None:
    shimmed.flag('allow_mutations')
    env = inst / '.env'
    kept = [
        ln
        for ln in env.read_text().splitlines()
        if not ln.startswith(('API_PORT=', 'OP_BIND_ADDRESS='))
    ]
    env.write_text('\n'.join([*kept, 'API_PORT=5803', 'OP_BIND_ADDRESS=0.0.0.0']) + '\n')
    done = cli(shimmed, inst, 'user', 'setup-link')
    assert done.returncode == 0, done.stderr
    last = _run_lines(shimmed)[-1].rstrip()
    assert last.endswith('--no-web-app --api-url http://127.0.0.1:5803')
    assert '5184' not in last


def test_an_install_with_the_web_app_makes_its_link_without_the_flag(
    shimmed: Shimmed, inst: Path
) -> None:
    shimmed.flag('allow_mutations')
    env = inst / '.env'
    kept = [ln for ln in env.read_text().splitlines() if not ln.startswith('COMPOSE_PROFILES=')]
    env.write_text('\n'.join([*kept, 'COMPOSE_PROFILES=curation,cropwright']) + '\n')
    done = cli(shimmed, inst, 'user', 'setup-link')
    assert done.returncode == 0, done.stderr
    assert _run_lines(shimmed)[-1].rstrip().endswith('python -m scripts.admin.users setup-link')


def test_list_forwards_the_state_filter(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('allow_mutations')
    assert cli(shimmed, inst, 'user', 'list').returncode == 0
    assert _run_lines(shimmed)[-1].rstrip().endswith('python -m scripts.admin.users list')
    assert cli(shimmed, inst, 'user', 'list', '--state', 'disabled').returncode == 0
    assert _run_lines(shimmed)[-1].rstrip().endswith('users list --state disabled')


@pytest.mark.parametrize('command', ['disable', 'enable', 'sessions-revoke'])
def test_the_person_commands_forward_the_email_and_never_put_a_password_on_argv(
    shimmed: Shimmed, inst: Path, command: str
) -> None:
    shimmed.flag('allow_mutations')
    done = cli(shimmed, inst, 'user', command, 'ben@example.test')
    assert done.returncode == 0, done.stderr
    assert (
        _run_lines(shimmed)[-1]
        .rstrip()
        .endswith(f'python -m scripts.admin.users {command} ben@example.test')
    )


@pytest.mark.parametrize(
    'args',
    [['disable'], ['enable', 'a', 'b'], ['sessions-revoke'], ['list', 'x'], ['list', '--state']],
)
def test_the_person_commands_refuse_a_wrong_argument_count(
    shimmed: Shimmed, inst: Path, args: list[str]
) -> None:
    shimmed.flag('allow_mutations')
    assert cli(shimmed, inst, 'user', *args).returncode == 2
    assert _run_lines(shimmed) == []


@pytest.mark.parametrize('args', [['reset-link'], ['reset-link', 'a', 'b'], ['setup-link', 'x']])
def test_the_link_commands_refuse_a_wrong_argument_count(
    shimmed: Shimmed, inst: Path, args: list[str]
) -> None:
    shimmed.flag('allow_mutations')
    done = cli(shimmed, inst, 'user', *args)
    assert done.returncode == 2
    assert _run_lines(shimmed) == []
