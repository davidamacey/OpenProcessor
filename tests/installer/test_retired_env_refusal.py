"""The installer and the deploy CLI refuse a .env that sets a removed name, and an install made with
the retired control-plane-only mode."""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

from _setup_dry_run_helpers import configure, dry


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed


def _install(shimmed: Shimmed) -> Path:
    assert configure(shimmed).returncode == 0
    return (shimmed.root / 'inst').resolve()


def _cli(shimmed: Shimmed, inst: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(inst / 'openprocessor'), *args],
        check=False,
        cwd=str(shimmed.root),
        env=shimmed.env(),
        capture_output=True,
        text=True,
        timeout=60,
        start_new_session=True,
    )


def test_cli_accepts_a_current_env(shimmed: Shimmed) -> None:
    inst = _install(shimmed)
    with (inst / '.env').open('a') as fh:
        fh.write('OP_CROPWRIGHT_PORT=5190\n')
    result = _cli(shimmed, inst, 'status')
    assert 'renamed' not in result.stdout + result.stderr


def test_cli_refuses_an_install_made_with_the_retired_control_plane_only_mode(
    shimmed: Shimmed,
) -> None:
    inst = _install(shimmed)
    (inst / 'docker-compose.cpu.yml').write_text('services: {}\n')
    result = _cli(shimmed, inst, 'status')
    assert result.returncode == 2, result.stderr
    assert 'control-plane-only' in result.stdout + result.stderr
    assert 'Triton' in result.stdout + result.stderr


REMOVED = 'OP_VIDEO_TRACKER'


def test_installer_refuses_a_removed_name_in_env(shimmed: Shimmed) -> None:
    inst = _install(shimmed)
    with (inst / '.env').open('a') as fh:
        fh.write(f'{REMOVED}=sort\n')
    result = dry(shimmed)
    assert result.returncode == 2, result.stderr
    assert f'{REMOVED} was removed' in result.stderr


def test_cli_refuses_a_removed_name_in_env(shimmed: Shimmed) -> None:
    inst = _install(shimmed)
    with (inst / '.env').open('a') as fh:
        fh.write(f'{REMOVED}=sort\n')
    result = _cli(shimmed, inst, 'status')
    assert result.returncode == 2, result.stderr
    assert f'{REMOVED} was removed' in result.stdout + result.stderr
