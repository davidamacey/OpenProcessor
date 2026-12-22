"""`openprocessor footprint` and the footprint line of `openprocessor config show`.

The footprint lives in the install's .env as OP_FOOTPRINT (written by the installer, scripts/lib/footprint.sh
holds the table). An install made before footprints existed has none and is `standard`.
"""

from __future__ import annotations

import re
import subprocess
from typing import TYPE_CHECKING

import pytest
from installer_harness import REPO_ROOT


if TYPE_CHECKING:
    from pathlib import Path

CLI_CORE = REPO_ROOT / 'scripts' / 'lib' / 'cli_core.sh'
CLI = REPO_ROOT / 'openprocessor'
STUBS = (
    '_env_value() { awk -F= -v k="$1" \'$1 == k { print substr($0, length(k) + 2) }\' "$PROJECT_DIR/.env"; }; '
    'log_error() { echo "$*" >&2; }; '
    '_run_setup() { echo "run_setup $*"; }; '
    # `claim=1` in the environment of the call stands for a train, probe or bake-off job holding cards
    '_vlm_in_api() { [[ "$1" == lock-check && "${claim:-0}" == 1 ]]; }; '
)


def _cli(tmp_path: Path, env_text: str, call: str) -> subprocess.CompletedProcess[str]:
    (tmp_path / '.env').write_text(env_text)
    return subprocess.run(
        [
            'bash',
            '-c',
            f'PROJECT_DIR="{tmp_path}"; source "{CLI_CORE}"; {STUBS} {call}',
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )


HOME_ENV = (
    'OP_FOOTPRINT=tiny\nAPI_WORKERS=1\nOP_TIERS=core,cropwright\n'
    'OP_PG_SHARED_BUFFERS=256MB\nOP_MODEL_IDLE_UNLOAD_S=300\n'
    'OP_MODEL_PRELOAD=yolov11_small_trt_end2end,pe_image_encoder\n'
)


def test_config_show_reports_the_footprint(tmp_path: Path) -> None:
    done = _cli(tmp_path, HOME_ENV, 'cmd_config show')
    assert done.returncode == 0, done.stderr
    assert 'footprint: tiny' in done.stdout.splitlines()


def test_config_show_reports_standard_for_an_install_without_one(tmp_path: Path) -> None:
    done = _cli(tmp_path, 'API_PORT=4603\n', 'cmd_config show')
    assert 'footprint: standard' in done.stdout.splitlines()


def test_footprint_show_names_the_layout_the_values_and_what_is_off(tmp_path: Path) -> None:
    done = _cli(tmp_path, HOME_ENV, 'cmd_footprint show')
    assert done.returncode == 0, done.stderr
    out = done.stdout
    assert out.startswith('footprint: tiny')
    assert '  layout: home' in out
    assert 'OP_PG_SHARED_BUFFERS=256MB' in out
    assert 'OP_MODEL_IDLE_UNLOAD_S=300' in out
    assert re.search(r'off: .*vlm', out)
    assert not re.search(r'off: .*cropwright', out)


def test_footprint_is_the_default_subcommand(tmp_path: Path) -> None:
    done = _cli(tmp_path, 'OP_TIERS=core\n', 'cmd_footprint')
    assert done.stdout.startswith('footprint: standard')
    assert '  layout: scale' in done.stdout


def test_a_footprint_the_env_does_not_know_is_an_error(tmp_path: Path) -> None:
    done = _cli(tmp_path, 'OP_FOOTPRINT=huge\n', 'cmd_footprint show')
    assert done.returncode == 1
    assert 'huge' in done.stderr


@pytest.mark.parametrize('name', ['auto', 'tiny', 'small', 'standard'])
def test_footprint_set_runs_the_installer_with_the_footprint(tmp_path: Path, name: str) -> None:
    done = _cli(tmp_path, HOME_ENV, f'cmd_footprint set {name} --yes')
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == f'run_setup --footprint {name} --yes'


def test_footprint_set_is_refused_while_a_job_holds_a_gpu_claim(tmp_path: Path) -> None:
    done = _cli(tmp_path, HOME_ENV, 'claim=1 cmd_footprint set small --yes')
    assert done.returncode == 1
    assert 'run_setup' not in done.stdout
    assert 'holds the GPUs' in done.stderr


@pytest.mark.parametrize(
    'call', ['cmd_footprint set', 'cmd_footprint set scale', 'cmd_footprint nope']
)
def test_footprint_set_refuses_what_it_does_not_know(tmp_path: Path, call: str) -> None:
    done = _cli(tmp_path, HOME_ENV, call)
    assert done.returncode == 2
    assert 'run_setup' not in done.stdout


def test_the_cli_dispatches_footprint() -> None:
    assert re.search(r'^\s*footprint\)', CLI.read_text(), re.MULTILINE)


def test_the_checkout_setup_refuses_an_unknown_footprint_with_exit_2() -> None:
    done = subprocess.run(
        ['bash', str(REPO_ROOT / 'scripts' / 'setup.sh'), '--footprint=scale'],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 2
    assert 'tiny, small or standard' in done.stdout + done.stderr
