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
    assert _run_lines(shimmed)[-1].rstrip().endswith('python -m scripts.admin.users setup-link')


def test_reset_link_forwards_the_email(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('allow_mutations')
    done = cli(shimmed, inst, 'user', 'reset-link', 'ben@example.test')
    assert done.returncode == 0, done.stderr
    assert (
        _run_lines(shimmed)[-1]
        .rstrip()
        .endswith('python -m scripts.admin.users reset-link ben@example.test')
    )


@pytest.mark.parametrize('args', [['reset-link'], ['reset-link', 'a', 'b'], ['setup-link', 'x']])
def test_the_link_commands_refuse_a_wrong_argument_count(
    shimmed: Shimmed, inst: Path, args: list[str]
) -> None:
    shimmed.flag('allow_mutations')
    done = cli(shimmed, inst, 'user', *args)
    assert done.returncode == 2
    assert _run_lines(shimmed) == []
