"""`./openprocessor places install`: it runs the one fetch-and-load command in the API image and
forwards only `--force`."""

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


def test_install_runs_the_loader_in_the_api_image(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('allow_mutations')
    done = cli(shimmed, inst, 'places', 'install')
    assert done.returncode == 0, done.stderr
    runs = _run_lines(shimmed)
    assert runs, shimmed.mutating_docker_calls()
    assert 'api-py python -m scripts.library.install_places' in runs[-1]
    assert '--force' not in runs[-1]


def test_force_is_forwarded(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('allow_mutations')
    assert cli(shimmed, inst, 'places', 'install', '--force').returncode == 0
    assert _run_lines(shimmed)[-1].rstrip().endswith('--force')


def test_a_failed_load_fails_the_command(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('allow_mutations')
    shimmed.flag('places_fail')
    assert cli(shimmed, inst, 'places', 'install').returncode == 1


@pytest.mark.parametrize('args', [['install', '--bogus'], ['wipe'], []])
def test_unknown_usage_exits_2_without_running(
    shimmed: Shimmed, inst: Path, args: list[str]
) -> None:
    shimmed.flag('allow_mutations')
    done = cli(shimmed, inst, 'places', *args)
    assert done.returncode == 2
    assert _run_lines(shimmed) == []
