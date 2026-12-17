"""A shell's OP_SECRETS_DIR never reaches an installed folder's compose calls.

A worktree exports OP_SECRETS_DIR at the main checkout's secrets (CLAUDE.md, "Services and compose") and compose reads the
shell before any env file, so an install made from that shell mounted the checkout's `secrets/tls` and cropwright and
phone-upload failed to create (test round R1, tier installs-fresh). An installed folder keeps its secrets in its own
./secrets; a source checkout keeps the variable (it is how a worktree finds the main checkout's).
Docs: https://docs.docker.com/compose/how-tos/environment-variables/envvars-precedence/ (the shell wins over an env file).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import test_cli_project
from installer_harness import install
from test_cli_compose_files import _make_checkout
from test_cli_project import cli


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

inst = test_cli_project.inst

LEAK = '/main/checkout/secrets'


def _secrets_dirs_of_the_ups(shimmed: Shimmed) -> list[str]:
    lines = (shimmed.state / 'up_env.log').read_text().splitlines()
    assert lines, 'no compose up was recorded'
    return [ln.rsplit('OP_SECRETS_DIR=', 1)[1] for ln in lines]


def test_the_installer_starts_the_stack_without_the_shells_secrets_dir(shimmed: Shimmed) -> None:
    done = install(shimmed, '--skip-models', OP_SECRETS_DIR=LEAK)
    assert done.returncode == 0, done.stderr[-2000:]
    assert set(_secrets_dirs_of_the_ups(shimmed)) == {'<unset>'}


def test_the_cli_of_an_installed_folder_starts_without_the_shells_secrets_dir(
    shimmed: Shimmed, inst: Path
) -> None:
    shimmed.flag('allow_mutations')
    done = cli(shimmed, inst, 'curation', 'up', OP_SECRETS_DIR=LEAK)
    assert done.returncode == 0, done.stderr
    assert set(_secrets_dirs_of_the_ups(shimmed)) == {'<unset>'}


def test_the_cli_of_a_source_checkout_keeps_the_shells_secrets_dir(
    shimmed: Shimmed, inst: Path
) -> None:
    shimmed.flag('allow_mutations')
    _make_checkout(inst)
    done = cli(shimmed, inst, 'curation', 'up', OP_SECRETS_DIR=LEAK)
    assert done.returncode == 0, done.stderr
    assert set(_secrets_dirs_of_the_ups(shimmed)) == {LEAK}
