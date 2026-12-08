"""`./openprocessor identity-text purge`: it forwards the project and the flag it was given; the
library's own mode decides whether the purge runs, not a deployment-wide setting."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import test_cli_project
from test_cli_project import cli


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

inst = test_cli_project.inst


def _ceiling(inst: Path, mode: str) -> None:
    with (inst / '.env').open('a') as fh:
        fh.write(f'\nOP_IDENTITY_TEXT_MAX_MODE={mode}\n')


def _run_lines(shimmed: Shimmed) -> list[str]:
    return [ln for ln in shimmed.mutating_docker_calls() if ' run ' in ln]


def test_the_project_is_forwarded_and_no_flag_is_added(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('allow_mutations')
    done = cli(shimmed, inst, 'identity-text', 'purge', '--project', 'lot')
    assert done.returncode == 0, done.stderr
    runs = _run_lines(shimmed)
    assert runs, shimmed.mutating_docker_calls()
    assert 'scripts.purge_identity_text' in runs[-1]
    assert runs[-1].rstrip().endswith('--project lot')


def test_dry_run_is_forwarded(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('allow_mutations')
    done = cli(shimmed, inst, 'identity-text', 'purge', '--dry-run', '--project', 'lot')
    assert done.returncode == 0, done.stderr
    assert _run_lines(shimmed)[-1].rstrip().endswith('--project lot --dry-run')


@pytest.mark.parametrize('ceiling', [None, 'raw', 'keyed', 'off'])
def test_yes_needs_no_deployment_ceiling_the_library_mode_decides(
    shimmed: Shimmed, inst: Path, ceiling: str | None
) -> None:
    """One library is purged while the others stay raw: the script and the job check the library's
    own mode, which every container reads from the database."""
    shimmed.flag('allow_mutations')
    if ceiling is not None:
        _ceiling(inst, ceiling)
    done = cli(shimmed, inst, 'identity-text', 'purge', '--project', 'lot', '--yes')
    assert done.returncode == 0, done.stderr
    assert _run_lines(shimmed)[-1].rstrip().endswith('--project lot --yes')


@pytest.mark.parametrize(
    'args',
    [
        [],
        ['wipe'],
        ['purge'],
        ['purge', '--project'],
        ['purge', '--project', 'lot', '--bogus'],
        ['purge', '--project', 'lot', '--yes', '--dry-run'],
    ],
)
def test_unknown_usage_exits_2_without_running(
    shimmed: Shimmed, inst: Path, args: list[str]
) -> None:
    shimmed.flag('allow_mutations')
    _ceiling(inst, 'off')
    done = cli(shimmed, inst, 'identity-text', *args)
    assert done.returncode == 2
    assert _run_lines(shimmed) == []
